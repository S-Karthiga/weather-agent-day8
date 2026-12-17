import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"

print("ENV FILE EXISTS:", env_path.exists())

loaded = load_dotenv(env_path, override=True)

print("ENV LOADED:", loaded)

print("GMAIL_USER:", bool(os.getenv("GMAIL_USER")))
print("GMAIL_APP_PASSWORD:", bool(os.getenv("GMAIL_APP_PASSWORD")))
print("MAIL_TO:", bool(os.getenv("MAIL_TO")))