#!/usr/bin/env python3
"""
Weather Travel Agent  (single file, Python 3.9+, standard library only)

Flow
  1. Fetch live weather for the exact coordinates below  (Open-Meteo, no API key)
  2. Discover and test Groq models, pick the first one that really works
  3. Ask the LLM for travel guidance (umbrella, car or bike, clothing, safety)
  4. Build a clean, professional HTML mail (tables only, no emojis)
  5. Send it through Gmail SMTP at the exact scheduled time

Run:
  python app.py            interactive console menu
  python app.py --run      start the scheduler directly
  python app.py --now      fetch, generate and send one mail immediately
  python app.py --preview  fetch and generate, print only (no mail)

Groq key, sender Gmail, App Password and receiver mails are asked at run time
(hidden input, memory only). Optional env vars skip the prompt:
  GROQ_API_KEY, GMAIL_USER, GMAIL_APP_PASSWORD, MAIL_TO
Gmail needs 2-Step Verification enabled and a 16 character App Password
(https://myaccount.google.com/apppasswords). The normal password will not work.
"""

import argparse
import html
import json
import os
import re
import smtplib
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate, make_msgid

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9
    ZoneInfo = None

# =============================================================================
# CONFIG  (edit this block)
# =============================================================================
LOCATION_NAME = "My Location"          # label shown in the mail
LATITUDE = 11.0168                     # replace with your exact latitude
LONGITUDE = 76.9558                    # replace with your exact longitude
TIMEZONE = "Asia/Kolkata"              # IANA timezone name

# Daily trigger times, local to TIMEZONE. Format HH:MM or HH:MM:SS
SCHEDULE_TIMES = ["06:30:00", "17:30:00"]
# Data fetch and LLM work start this many seconds BEFORE the trigger time, so
# the mail itself is sent at the exact second you scheduled.
PREPARE_LEAD_SECONDS = 90

# Credentials are asked at run time (hidden input, kept in memory only).
# If an environment variable is already set, it is used instead of asking.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GMAIL_USER = os.getenv("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
MAIL_TO = os.getenv("MAIL_TO", "")   # comma separated for many
SENDER_NAME = "Weather Travel Agent"

# Preferred Groq models, best first. Anything not listed by Groq is skipped,
# and every candidate is test-called before it is used.
PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]
NON_CHAT_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "playai", "embed",
                     "compound", "safeguard", "transcribe")

# If the machine was asleep or offline and the trigger is missed by more than
# this many seconds, the slot is skipped (older than this is no longer useful).
MISSED_GRACE_SECONDS = 1800
# A prepared report older than this at send time is refreshed first.
MAX_REPORT_AGE_SECONDS = 600
HTTP_TIMEOUT = 30
LOG_FILE = "weather_agent.log"
# =============================================================================

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
GROQ_BASE = "https://api.groq.com/openai/v1"
USER_AGENT = "weather-travel-agent/1.0 (python-urllib)"

WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}

_working_models_cache = None


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def tz():
    if ZoneInfo is None:
        return None
    try:
        return ZoneInfo(TIMEZONE)
    except Exception:
        return None


def now_local():
    z = tz()
    return datetime.now(z) if z else datetime.now().astimezone()


def log(msg, level="INFO"):
    line = f"[{now_local().strftime('%Y-%m-%d %H:%M:%S')}] {level:<5} {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def http_json(url, method="GET", headers=None, body=None, timeout=HTTP_TIMEOUT):
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {urllib.parse.urlparse(url).netloc}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from None


def compass(deg):
    if deg is None:
        return "-"
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((deg % 360) / 22.5 + 0.5) % 16]


def fmt(v, unit="", nd=0):
    if v is None:
        return "-"
    try:
        return f"{float(v):.{nd}f}{unit}"
    except (TypeError, ValueError):
        return f"{v}{unit}"


def aqi_label(aqi):
    if aqi is None:
        return "-"
    for limit, name in ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                        (200, "Unhealthy"), (300, "Very unhealthy")):
        if aqi <= limit:
            return name
    return "Hazardous"


# ----------------------------------------------------------------------------
# 1. Weather (Open-Meteo)
# ----------------------------------------------------------------------------
def fetch_weather():
    params = {
        "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
        "forecast_days": 2, "wind_speed_unit": "kmh", "temperature_unit": "celsius",
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "apparent_temperature", "is_day",
            "precipitation", "weather_code", "cloud_cover", "pressure_msl",
            "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]),
        "hourly": ",".join([
            "temperature_2m", "precipitation_probability", "precipitation",
            "weather_code", "wind_speed_10m", "visibility", "uv_index"]),
        "daily": ",".join([
            "weather_code", "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "precipitation_probability_max", "uv_index_max",
            "sunrise", "sunset", "wind_speed_10m_max", "wind_gusts_10m_max"]),
    }
    raw = http_json(OPEN_METEO_URL + "?" + urllib.parse.urlencode(params))

    cur = raw["current"]
    hourly = raw["hourly"]
    daily = raw["daily"]

    cur_dt = datetime.fromisoformat(cur["time"]).replace(minute=0, second=0, microsecond=0)
    times = [datetime.fromisoformat(t) for t in hourly["time"]]
    start = next((i for i, t in enumerate(times) if t >= cur_dt), 0)

    next_hours = []
    for i in range(start, min(start + 12, len(times)), 2):
        next_hours.append({
            "time": times[i].strftime("%H:%M"),
            "temp_c": hourly["temperature_2m"][i],
            "rain_probability_pct": hourly["precipitation_probability"][i],
            "rain_mm": hourly["precipitation"][i],
            "condition": WMO.get(hourly["weather_code"][i], "Unknown"),
            "wind_kmh": hourly["wind_speed_10m"][i],
            "visibility_km": None if hourly["visibility"][i] is None else round(hourly["visibility"][i] / 1000, 1),
            "uv_index": hourly["uv_index"][i],
        })

    aqi = {}
    try:
        aq = http_json(AIR_QUALITY_URL + "?" + urllib.parse.urlencode({
            "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
            "current": "us_aqi,pm2_5,pm10"}))
        aqi = aq.get("current", {})
    except Exception as exc:  # air quality is optional
        log(f"Air quality unavailable: {exc}", "WARN")

    wx = {
        "location": LOCATION_NAME,
        "latitude": raw.get("latitude"),
        "longitude": raw.get("longitude"),
        "elevation_m": raw.get("elevation"),
        "observed_at": cur["time"].replace("T", " "),
        "current": {
            "temp_c": cur["temperature_2m"],
            "feels_like_c": cur["apparent_temperature"],
            "humidity_pct": cur["relative_humidity_2m"],
            "condition": WMO.get(cur["weather_code"], "Unknown"),
            "is_day": bool(cur["is_day"]),
            "precipitation_mm": cur["precipitation"],
            "cloud_cover_pct": cur["cloud_cover"],
            "pressure_hpa": cur["pressure_msl"],
            "wind_kmh": cur["wind_speed_10m"],
            "wind_dir": compass(cur["wind_direction_10m"]),
            "gust_kmh": cur["wind_gusts_10m"],
        },
        "next_hours": next_hours,
        "today": {
            "condition": WMO.get(daily["weather_code"][0], "Unknown"),
            "max_c": daily["temperature_2m_max"][0],
            "min_c": daily["temperature_2m_min"][0],
            "rain_total_mm": daily["precipitation_sum"][0],
            "rain_probability_max_pct": daily["precipitation_probability_max"][0],
            "uv_index_max": daily["uv_index_max"][0],
            "sunrise": daily["sunrise"][0][-5:],
            "sunset": daily["sunset"][0][-5:],
            "wind_max_kmh": daily["wind_speed_10m_max"][0],
            "gust_max_kmh": daily["wind_gusts_10m_max"][0],
        },
        "air_quality": {
            "us_aqi": aqi.get("us_aqi"),
            "category": aqi_label(aqi.get("us_aqi")),
            "pm2_5": aqi.get("pm2_5"),
            "pm10": aqi.get("pm10"),
        },
    }
    return wx


# ----------------------------------------------------------------------------
# 2. Groq model discovery and verification
# ----------------------------------------------------------------------------
def groq_headers():
    return {"Authorization": f"Bearer {GROQ_API_KEY}"}


def groq_list_models():
    data = http_json(GROQ_BASE + "/models", headers=groq_headers())
    return [m["id"] for m in data.get("data", []) if m.get("active", True)]


def rank_models(ids):
    chat = [i for i in ids if not any(k in i.lower() for k in NON_CHAT_KEYWORDS)]
    first = [m for m in PREFERRED_MODELS if m in chat]
    rest = sorted(m for m in chat if m not in first)
    return first + rest


def groq_chat(model, messages, max_tokens=1200, temperature=0.2):
    body = {"model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature}
    data = http_json(GROQ_BASE + "/chat/completions", method="POST",
                     headers=groq_headers(), body=body, timeout=60)
    return data["choices"][0]["message"].get("content") or ""


def probe_model(model):
    """Return (ok, detail). A model is usable only if it answers a real request."""
    try:
        t0 = time.time()
        out = groq_chat(model, [{"role": "user", "content": "Reply with the single word OK."}],
                        max_tokens=64, temperature=0)
        if not out.strip():
            return False, "empty response"
        return True, f"{time.time() - t0:.1f}s"
    except Exception as exc:
        return False, str(exc)[:120]


def working_models(force=False, verbose=True, stop_after=3):
    """Discover, rank and test models. Caches the verified list for this session."""
    global _working_models_cache
    if _working_models_cache and not force:
        return _working_models_cache
    if not GROQ_API_KEY:
        raise RuntimeError("Groq API key not provided.")
    ranked = rank_models(groq_list_models())
    if verbose:
        log(f"Groq lists {len(ranked)} candidate chat models")
    good = []
    for m in ranked:
        ok, detail = probe_model(m)
        if verbose:
            log(f"  model check  {m:<48} {'WORKING' if ok else 'FAILED'}  {detail if not ok else ''}")
        if ok:
            good.append(m)
            if stop_after and len(good) >= stop_after:
                break
    if not good:
        raise RuntimeError("No usable Groq model found. Check the API key and quota.")
    _working_models_cache = good
    return good


# ----------------------------------------------------------------------------
# 3. Travel advice (LLM with rule based fallback)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise, concise travel weather advisor. Using only the supplied weather data, "
    "advise a person who may travel by car or two-wheeler today. Be practical and specific, "
    "mention numbers where helpful, no emojis, no markdown. "
    "Respond with ONLY one JSON object with exactly these keys: "
    '"summary" (string, max 2 sentences), '
    '"umbrella" ({"carry": "Yes" | "No" | "Optional", "reason": string}), '
    '"vehicle" ({"recommended": "Car" | "Bike" | "Either", "reason": string}), '
    '"clothing" (string), '
    '"best_travel_window" (string, based on the hourly data), '
    '"health_and_safety" (array of 2 to 4 short strings), '
    '"other_tips" (array of 1 to 3 short strings).'
)


def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


def normalise_advice(a):
    def s(v, d="-"):
        return str(v).strip() if v not in (None, "") else d

    def lst(v):
        if isinstance(v, list):
            return [s(x) for x in v if s(x) != "-"]
        return [s(v)] if v else []

    um = a.get("umbrella") if isinstance(a.get("umbrella"), dict) else {}
    ve = a.get("vehicle") if isinstance(a.get("vehicle"), dict) else {}
    return {
        "summary": s(a.get("summary")),
        "umbrella": {"carry": s(um.get("carry")), "reason": s(um.get("reason"))},
        "vehicle": {"recommended": s(ve.get("recommended")), "reason": s(ve.get("reason"))},
        "clothing": s(a.get("clothing")),
        "best_travel_window": s(a.get("best_travel_window")),
        "health_and_safety": lst(a.get("health_and_safety")),
        "other_tips": lst(a.get("other_tips")),
    }


def rule_based_advice(wx):
    c, t = wx["current"], wx["today"]
    rain_p = max([h["rain_probability_pct"] or 0 for h in wx["next_hours"]] + [0])
    gust = max(c["gust_kmh"] or 0, t["gust_max_kmh"] or 0)
    wet = rain_p >= 40 or (c["precipitation_mm"] or 0) > 0.1
    heavy = (t["rain_total_mm"] or 0) >= 10 or "Heavy" in c["condition"] or "Thunder" in c["condition"]
    aqi = wx["air_quality"]["us_aqi"]
    safety = []
    if (t["uv_index_max"] or 0) >= 6:
        safety.append(f"UV index up to {fmt(t['uv_index_max'], '', 0)}: use sunscreen and avoid midday sun.")
    if aqi is not None and aqi > 100:
        safety.append(f"US AQI {aqi:.0f} ({aqi_label(aqi)}): consider a mask on open vehicles.")
    if gust >= 40:
        safety.append(f"Gusts up to {gust:.0f} km/h: take extra care on two-wheelers and near large vehicles.")
    if not safety:
        safety.append("No significant weather hazards in the data.")
    return {
        "summary": f"{c['condition']} at {fmt(c['temp_c'], ' C')}, feels like {fmt(c['feels_like_c'], ' C')}. "
                   f"Peak rain probability over the next 12 hours is {rain_p:.0f} percent.",
        "umbrella": {"carry": "Yes" if wet else "No",
                     "reason": f"Rain probability reaches {rain_p:.0f} percent in the next 12 hours."},
        "vehicle": {"recommended": "Car" if (heavy or gust >= 40 or wet) else "Bike",
                    "reason": "Wet or windy conditions favour an enclosed vehicle." if (heavy or gust >= 40 or wet)
                    else "Dry conditions with manageable wind."},
        "clothing": "Light breathable clothing." if (c["temp_c"] or 0) >= 26 else "Comfortable layers.",
        "best_travel_window": "See the hourly table for the lowest rain probability.",
        "health_and_safety": safety,
        "other_tips": ["Advice generated by built-in rules because the LLM was unavailable."],
    }


def generate_advice(wx):
    """Returns (advice_dict, model_used_or_label)."""
    payload = json.dumps({k: wx[k] for k in ("location", "observed_at", "current", "next_hours",
                                              "today", "air_quality")}, indent=1)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Weather data:\n" + payload}]
    try:
        models = working_models()
    except Exception as exc:
        log(f"LLM unavailable: {exc}", "WARN")
        return rule_based_advice(wx), "Built-in rules (LLM unavailable)"

    global _working_models_cache
    for model in list(models):
        try:
            log(f"Generating advice with {model}")
            out = groq_chat(model, messages, max_tokens=1500)
            return normalise_advice(extract_json(out)), model
        except Exception as exc:
            log(f"Model {model} failed: {str(exc)[:150]}", "WARN")
            _working_models_cache = [m for m in models if m != model] or None
    return rule_based_advice(wx), "Built-in rules (LLM unavailable)"


# ----------------------------------------------------------------------------
# 4. Mail template
# ----------------------------------------------------------------------------
def wait_for_network(max_seconds=120):
    """Wait until DNS works again (after Wi-Fi drops or wake-up from sleep)."""
    end = time.time() + max_seconds
    warned = False
    while True:
        try:
            socket.getaddrinfo("smtp.gmail.com", 465)
            return True
        except OSError:
            if not warned:
                log("No internet connection, waiting for it to return...", "WARN")
                warned = True
            if time.time() >= end:
                return False
            time.sleep(3)


def keep_awake(on=True):
    """Windows: stop the PC from idle-sleeping while the scheduler runs."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000000 | (0x00000001 if on else 0)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def build_report(prepared_for=None):
    wait_for_network(60)
    log("Fetching weather from Open-Meteo")
    wx = fetch_weather()
    advice, model = generate_advice(wx)
    return {"wx": wx, "advice": advice, "model": model,
            "generated_at": now_local().strftime("%Y-%m-%d %H:%M:%S"),
            "ts": time.time()}


def _e(v):
    return html.escape(str(v))


def _table(headers, rows, col_widths=None):
    th_style = ("padding:8px 10px;border:1px solid #d9d9d9;background:#f3f4f6;color:#222222;"
                "text-align:left;font-weight:bold;font-size:13px;")
    td_style = "padding:8px 10px;border:1px solid #d9d9d9;color:#333333;font-size:13px;vertical-align:top;"
    out = ['<table role="presentation" cellpadding="0" cellspacing="0" width="100%" '
           'style="border-collapse:collapse;margin:0 0 22px 0;">']
    if headers:
        out.append("<tr>")
        for i, h in enumerate(headers):
            w = f' width="{col_widths[i]}"' if col_widths else ""
            out.append(f'<th{w} style="{th_style}">{_e(h)}</th>')
        out.append("</tr>")
    for r in rows:
        out.append("<tr>" + "".join(f'<td style="{td_style}">{_e(c)}</td>' for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _h(text):
    return (f'<div style="font-size:15px;font-weight:bold;color:#222222;margin:0 0 8px 0;'
            f'padding-bottom:4px;border-bottom:1px solid #d9d9d9;">{_e(text)}</div>')


def render_html(rep):
    wx, ad = rep["wx"], rep["advice"]
    c, t, aq = wx["current"], wx["today"], wx["air_quality"]

    current_rows = [
        ["Condition", c["condition"], "Temperature", fmt(c["temp_c"], " C", 1)],
        ["Feels like", fmt(c["feels_like_c"], " C", 1), "Humidity", fmt(c["humidity_pct"], " %")],
        ["Wind", f"{fmt(c['wind_kmh'], ' km/h')} {c['wind_dir']}", "Gusts", fmt(c["gust_kmh"], " km/h")],
        ["Precipitation", fmt(c["precipitation_mm"], " mm", 1), "Cloud cover", fmt(c["cloud_cover_pct"], " %")],
        ["Pressure", fmt(c["pressure_hpa"], " hPa"),
         "Air quality", f"{fmt(aq['us_aqi'])} ({aq['category']})" if aq["us_aqi"] is not None else "-"],
    ]
    advice_rows = [
        ["Umbrella", ad["umbrella"]["carry"], ad["umbrella"]["reason"]],
        ["Vehicle", ad["vehicle"]["recommended"], ad["vehicle"]["reason"]],
        ["Clothing", "-", ad["clothing"]],
        ["Best travel window", "-", ad["best_travel_window"]],
    ]
    hour_rows = [[h["time"], h["condition"], fmt(h["temp_c"], " C"), fmt(h["rain_probability_pct"], " %"),
                  fmt(h["rain_mm"], " mm", 1), fmt(h["wind_kmh"], " km/h"), fmt(h["visibility_km"], " km", 1)]
                 for h in wx["next_hours"]]
    today_rows = [
        ["Condition", t["condition"]],
        ["Minimum / Maximum", f"{fmt(t['min_c'], ' C', 1)} / {fmt(t['max_c'], ' C', 1)}"],
        ["Total rain / Peak probability", f"{fmt(t['rain_total_mm'], ' mm', 1)} / {fmt(t['rain_probability_max_pct'], ' %')}"],
        ["Peak wind / Peak gust", f"{fmt(t['wind_max_kmh'], ' km/h')} / {fmt(t['gust_max_kmh'], ' km/h')}"],
        ["UV index (max)", fmt(t["uv_index_max"], "", 1)],
        ["Sunrise / Sunset", f"{t['sunrise']} / {t['sunset']}"],
    ]
    notes = [["Health and safety", n] for n in ad["health_and_safety"]] + \
            [["Other", n] for n in ad["other_tips"]]

    body = (
        f'<div style="font-size:20px;font-weight:bold;color:#222222;margin-bottom:4px;">Weather and Travel Briefing</div>'
        f'<div style="font-size:13px;color:#555555;margin-bottom:20px;">{_e(wx["location"])} '
        f'({wx["latitude"]:.4f}, {wx["longitude"]:.4f}) &nbsp;|&nbsp; Observed {_e(wx["observed_at"])}</div>'
        + _h("Summary")
        + f'<p style="font-size:14px;line-height:1.5;color:#333333;margin:0 0 22px 0;">{_e(ad["summary"])}</p>'
        + _h("Travel Guidance")
        + _table(["Item", "Recommendation", "Reason"], advice_rows, ["20%", "18%", "62%"])
        + _h("Current Conditions")
        + _table(None, current_rows, ["20%", "30%", "20%", "30%"])
        + _h("Next 12 Hours")
        + _table(["Time", "Condition", "Temp", "Rain prob.", "Rain", "Wind", "Visibility"], hour_rows)
        + _h("Today")
        + _table(None, today_rows, ["40%", "60%"])
        + (_h("Notes") + _table(None, notes, ["25%", "75%"]) if notes else "")
        + f'<div style="font-size:11px;color:#777777;border-top:1px solid #d9d9d9;padding-top:10px;">'
          f'Data: Open-Meteo. Guidance: {_e(rep["model"])}. Generated {_e(rep["generated_at"])} ({_e(TIMEZONE)}). '
          f'Forecasts are estimates; verify local conditions before travel.</div>'
    )
    return ('<!DOCTYPE html><html><head><meta charset="utf-8"></head>'
            '<body style="margin:0;padding:0;background:#ffffff;">'
            '<div style="max-width:680px;margin:0 auto;padding:24px;font-family:Arial,Helvetica,sans-serif;">'
            + body + "</div></body></html>")


def render_text(rep):
    wx, ad = rep["wx"], rep["advice"]
    c, t = wx["current"], wx["today"]
    lines = [
        "WEATHER AND TRAVEL BRIEFING",
        f"{wx['location']} ({wx['latitude']:.4f}, {wx['longitude']:.4f})  Observed {wx['observed_at']}",
        "", "SUMMARY", ad["summary"], "",
        "TRAVEL GUIDANCE",
        f"  Umbrella : {ad['umbrella']['carry']} - {ad['umbrella']['reason']}",
        f"  Vehicle  : {ad['vehicle']['recommended']} - {ad['vehicle']['reason']}",
        f"  Clothing : {ad['clothing']}",
        f"  Best time: {ad['best_travel_window']}", "",
        "CURRENT",
        f"  {c['condition']}, {fmt(c['temp_c'], ' C', 1)} (feels {fmt(c['feels_like_c'], ' C', 1)}), "
        f"humidity {fmt(c['humidity_pct'], '%')}, wind {fmt(c['wind_kmh'], ' km/h')} {c['wind_dir']}, "
        f"gust {fmt(c['gust_kmh'], ' km/h')}", "",
        "NEXT 12 HOURS",
    ]
    for h in wx["next_hours"]:
        lines.append(f"  {h['time']}  {h['condition']:<24} {fmt(h['temp_c'], ' C'):>6}  "
                     f"rain {fmt(h['rain_probability_pct'], '%'):>4}  wind {fmt(h['wind_kmh'], ' km/h')}")
    lines += ["", "TODAY",
              f"  {t['condition']}, {fmt(t['min_c'], ' C', 1)} to {fmt(t['max_c'], ' C', 1)}, "
              f"rain {fmt(t['rain_total_mm'], ' mm', 1)}, UV max {fmt(t['uv_index_max'], '', 1)}, "
              f"sunrise {t['sunrise']}, sunset {t['sunset']}", ""]
    for n in ad["health_and_safety"] + ad["other_tips"]:
        lines.append(f"  - {n}")
    lines += ["", f"Data: Open-Meteo. Guidance: {rep['model']}. Generated {rep['generated_at']}."]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 5. Mail delivery (Gmail SMTP)
# ----------------------------------------------------------------------------
def recipients():
    return [r.strip() for r in MAIL_TO.split(",") if r.strip()]


EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+$")


def check_mail_config():
    problems = []
    if not EMAIL_RE.match(GMAIL_USER):
        problems.append("sender Gmail address not provided")
    if not GMAIL_APP_PASSWORD:
        problems.append("Gmail App Password not provided")
    rc = recipients()
    if not rc or not all(EMAIL_RE.match(r) for r in rc):
        problems.append("receiver address(es) not provided or invalid")
    return problems


def ask_secret(prompt):
    try:
        import getpass
        return getpass.getpass(prompt).strip()
    except Exception:  # some IDE consoles have no hidden input
        return input(prompt).strip()


def ask_value(prompt, validator=None, secret=False, current=""):
    hint = " [Enter to keep current]" if current else ""
    while True:
        val = ask_secret(f"{prompt}{hint}: ") if secret else input(f"{prompt}{hint}: ").strip()
        if not val and current:
            return current
        if val and (validator is None or validator(val)):
            return val
        print("  Invalid or empty value, please try again.")


def ensure_credentials(need_mail=True, need_groq=True, force=False):
    """Ask for any credential that is missing (or all of them when force=True)."""
    global GROQ_API_KEY, GMAIL_USER, GMAIL_APP_PASSWORD, MAIL_TO, _working_models_cache
    if need_groq and (force or not GROQ_API_KEY):
        GROQ_API_KEY = ask_value("Groq API key, starts with gsk_ (hidden)",
                                 lambda v: v.startswith("gsk_") and " " not in v and len(v) > 20,
                                 secret=True, current=GROQ_API_KEY if force else "")
        _working_models_cache = None
    if need_mail:
        if force or not EMAIL_RE.match(GMAIL_USER):
            GMAIL_USER = ask_value("Sender Gmail address", EMAIL_RE.match, current=GMAIL_USER if force else "")
        if force or not GMAIL_APP_PASSWORD:
            GMAIL_APP_PASSWORD = ask_value("Gmail App Password, 16 characters (hidden)", secret=True,
                                           current=GMAIL_APP_PASSWORD if force else "").replace(" ", "")
        if force or not recipients() or not all(EMAIL_RE.match(r) for r in recipients()):
            MAIL_TO = ask_value("Receiver email(s), comma separated",
                                lambda v: all(EMAIL_RE.match(x.strip()) for x in v.split(",") if x.strip()),
                                current=MAIL_TO if force else "")


def smtp_connect():
    ctx = ssl.create_default_context()
    server = smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=HTTP_TIMEOUT)
    server.login(GMAIL_USER, GMAIL_APP_PASSWORD.replace(" ", ""))
    return server


def send_mail(subject, html_body, text_body, retries=3):
    problems = check_mail_config()
    if problems:
        raise RuntimeError("; ".join(problems))
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = formataddr((SENDER_NAME, GMAIL_USER))
    msg["To"] = ", ".join(recipients())
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid()
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    last = None
    for attempt in range(1, retries + 1):
        try:
            wait_for_network(90)
            with smtp_connect() as server:
                server.sendmail(GMAIL_USER, recipients(), msg.as_string())
            log(f"Mail sent to {', '.join(recipients())}")
            return
        except smtplib.SMTPAuthenticationError:
            raise RuntimeError("Gmail rejected the login. Use a 16 character App Password "
                               "(2-Step Verification must be on).") from None
        except Exception as exc:
            last = exc
            log(f"Send attempt {attempt}/{retries} failed: {exc}", "WARN")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Mail could not be sent: {last}")


def deliver(rep):
    c = rep["wx"]["current"]
    subject = (f"Weather and Travel Briefing - {rep['wx']['location']} - "
               f"{now_local().strftime('%d %b %Y %H:%M')} - {c['condition']}, {fmt(c['temp_c'], ' C')}")
    send_mail(subject, render_html(rep), render_text(rep))


# ----------------------------------------------------------------------------
# 6. Precise scheduler
# ----------------------------------------------------------------------------
def parse_time(s):
    s = s.strip()
    for f in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(s, f).time()
        except ValueError:
            continue
    raise ValueError(f"Invalid time '{s}'. Use HH:MM or HH:MM:SS (24 hour).")


def next_run(times, now):
    cands = []
    for s in times:
        tm = parse_time(s)
        for day in (0, 1):
            d = (now + timedelta(days=day)).date()
            cands.append(datetime.combine(d, tm, tzinfo=now.tzinfo))
    return min(c for c in cands if c > now)


def wait_until(target, label):
    """Sleep with sub-millisecond convergence; shows a live countdown."""
    last_shown = None
    while True:
        remaining = (target - now_local()).total_seconds()
        if remaining <= 0:
            break
        whole = int(remaining)
        if whole != last_shown:
            h, rem = divmod(whole, 3600)
            m, s = divmod(rem, 60)
            sys.stdout.write(f"\r  {label}: {h:02d}:{m:02d}:{s:02d}   ")
            sys.stdout.flush()
            last_shown = whole
        time.sleep(min(1.0, remaining / 2) if remaining > 0.002 else 0.0005)
    sys.stdout.write("\r" + " " * 60 + "\r")


def run_scheduler():
    ensure_credentials()
    keep_awake(True)
    try:
        _scheduler_loop()
    finally:
        keep_awake(False)


def _scheduler_loop():
    problems = check_mail_config()
    if problems:
        print("Cannot start the scheduler: " + "; ".join(problems))
        return
    if not SCHEDULE_TIMES:
        print("No schedule times configured.")
        return
    log("Scheduler started. Times: " + ", ".join(SCHEDULE_TIMES) + f"  ({TIMEZONE}). Press Ctrl+C to stop.")
    while True:
        target = next_run(SCHEDULE_TIMES, now_local())
        prep_at = target - timedelta(seconds=PREPARE_LEAD_SECONDS)
        log(f"Next mail at {target.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        if prep_at > now_local():
            wait_until(prep_at, "Data preparation starts in")
        rep = None
        try:
            rep = build_report()
            log("Report prepared and ready")
        except Exception as exc:
            log(f"Report preparation failed: {exc}", "ERROR")
        wait_until(target, "Mail will be sent in")
        fired = now_local()
        late = (fired - target).total_seconds()
        if late > MISSED_GRACE_SECONDS:
            log(f"Slot {target.strftime('%H:%M:%S')} missed by {late/60:.0f} min "
                f"(computer asleep or offline). Skipping.", "WARN")
            time.sleep(1)
            continue
        if late > 5:
            log(f"Woke up {late:.0f}s after the scheduled time. Sending now with fresh data.", "WARN")
        if rep is None or late > 5 or time.time() - rep.get("ts", 0) > MAX_REPORT_AGE_SECONDS:
            try:
                rep = build_report()
            except Exception as exc:
                log(f"Report failed, skipping this slot: {exc}", "ERROR")
                time.sleep(1)
                continue
        try:
            log(f"Trigger fired at {fired.strftime('%H:%M:%S.%f')[:-3]}")
            deliver(rep)
        except Exception as exc:
            log(f"Delivery failed: {exc}", "ERROR")
        time.sleep(1)  # guarantee the next target is strictly in the future


# ----------------------------------------------------------------------------
# Console UI
# ----------------------------------------------------------------------------
def banner():
    print("=" * 68)
    print("  WEATHER TRAVEL AGENT")
    print("=" * 68)
    print(f"  Location : {LOCATION_NAME} ({LATITUDE}, {LONGITUDE})")
    print(f"  Timezone : {TIMEZONE}    Now: {now_local().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Schedule : {', '.join(SCHEDULE_TIMES) if SCHEDULE_TIMES else 'none'}")
    print(f"  Mail     : {GMAIL_USER or '(not set)'}  ->  {MAIL_TO or '(not set)'}")
    print(f"  Groq key : {'set (' + GROQ_API_KEY[:4] + '...)' if GROQ_API_KEY else '(not set)'}")
    print("-" * 68)


def menu():
    print("  1  Start scheduler (send mail at scheduled times)")
    print("  2  Fetch, generate and send mail now")
    print("  3  Preview report in console (no mail)")
    print("  4  Check Groq models (test all candidates)")
    print("  5  Test Gmail SMTP login")
    print("  6  Edit schedule times (this session)")
    print("  7  Change Groq key / sender / receiver")
    print("  0  Exit")


def edit_schedule():
    global SCHEDULE_TIMES
    print("Enter clock times (24 hour) separated by commas, e.g. 06:30, 17:45:30")
    print("Or type +N for N minutes from now, e.g. +2")
    raw = input("Times: ").strip()
    if not raw:
        return
    times = []
    try:
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.startswith("+"):
                mins = float(tok[1:].lower().rstrip("m").strip())
                times.append((now_local() + timedelta(minutes=mins)).strftime("%H:%M:%S"))
            else:
                times.append(parse_time(tok).strftime("%H:%M:%S"))
    except ValueError as exc:
        print(f"Invalid input: {exc}")
        return
    SCHEDULE_TIMES = sorted(set(times))
    print("Schedule set to: " + ", ".join(SCHEDULE_TIMES))
    print("Now press 1 straight away to start the scheduler.")
    print("(To keep times permanently, edit SCHEDULE_TIMES in the CONFIG block.)")


def action(fn):
    try:
        fn()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        log(str(exc), "ERROR")


def cmd_change_credentials():
    ensure_credentials(force=True)


def cmd_now():
    ensure_credentials()
    rep = build_report()
    deliver(rep)


def cmd_preview():
    ensure_credentials(need_mail=False)
    print()
    print(render_text(build_report()))


def cmd_models():
    ensure_credentials(need_mail=False)
    good = working_models(force=True, verbose=True, stop_after=None)
    print("\nUsable models, best first:")
    for m in good:
        print("  " + m)


def cmd_smtp():
    ensure_credentials(need_groq=False)
    problems = check_mail_config()
    if problems:
        print("Fix config first: " + "; ".join(problems))
        return
    try:
        smtp_connect().quit()
        print("Gmail SMTP login OK.")
    except smtplib.SMTPAuthenticationError:
        print("Login rejected. Use a 16 character Google App Password (2-Step Verification required).")


def main():
    parser = argparse.ArgumentParser(description="Weather Travel Agent")
    parser.add_argument("--run", action="store_true", help="start the scheduler")
    parser.add_argument("--now", action="store_true", help="send one mail immediately")
    parser.add_argument("--preview", action="store_true", help="print a report, no mail")
    args = parser.parse_args()

    if args.run:
        return action(run_scheduler)
    if args.now:
        return action(cmd_now)
    if args.preview:
        return action(cmd_preview)

    handlers = {"1": run_scheduler, "2": cmd_now, "3": cmd_preview,
                "4": cmd_models, "5": cmd_smtp, "6": edit_schedule,
                "7": cmd_change_credentials}
    while True:
        print()
        banner()
        menu()
        try:
            choice = input("\nSelect option: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return
        if choice == "0":
            print("Goodbye.")
            return
        if choice in handlers:
            action(handlers[choice])
        else:
            print("Please choose a number from the menu.")


if __name__ == "__main__":
    main()

