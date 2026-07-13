"""
sample_sensitive.py — A realistic Python config/client file
intentionally containing various types of sensitive information.
Used to test the CodeScanner.
"""

import os
import requests

# ── Hardcoded credentials ────────────────────────────────────────────────────

API_KEY     = "***"
SECRET_KEY  = "***"
password    = "***"
ACCESS_TOKEN = "***"

# ── Database connection strings ──────────────────────────────────────────────

DATABASE_URL    = "postgresql://<CREDENTIALS>@prod-db.example.com:5432/appdb"
REDIS_URL       = "redis://<CREDENTIALS>@cache.example.com:6379/0"
MONGO_URI       = "mongodb://<CREDENTIALS>@mongo.example.com:27017/mydb"

# ── *** / SMTP credentials ─────────────────────────────────────────────────

SMTP_HOST       = "***"
SMTP_USER       = "***"
SMTP_PASSWORD   = "***"

# ── IP addresses and URLs ────────────────────────────────────────────────────

SERVER_IP       = "***"
INTERNAL_IP     = "***"
WEBHOOK_URL     = "***"

# ── Function call with keyword argument ─────────────────────────────────────

def get_openai_client():
    import openai
    return openai.OpenAI(
        api_key="***",
        organization="***",
    )

# ── Dict with sensitive keys ─────────────────────────────────────────────────

DB_CONFIG = {
    "host":     "***",
    "port":     5432,
    "user":     "admin",
    "password": "***",
    "database": "appdb",
}

AWS_CONFIG = {
    "aws_access_key_id":     "AKIAIOSFODNN7EXAMPLE",
    "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "region": "us-east-1",
}

# ── Comment with sensitive data ──────────────────────────────────────────────

# The staging API key is: ***
# SMTP password backup: ***
# Admin email: ***

# ── Hardcoded in a function ───────────────────────────────────────────────────

def connect_to_legacy_db():
    conn_str = "mssql://<CREDENTIALS>@legacy-server.corp.com:1433/LegacyDB"
    return conn_str

# ── Environment variable with fallback (should flag the fallback) ────────────

STRIPE_KEY = os.environ.get("STRIPE_SECRET_KEY", "sk_live_AbCdEfGhIjKlMnOpQrSt")
SENDGRID   = os.environ.get("SENDGRID_API_KEY",  "SG.ABCdefGHIjklMNOpqrSTUvwx")
