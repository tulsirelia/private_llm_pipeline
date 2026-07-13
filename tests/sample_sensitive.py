"""
sample_sensitive.py — A realistic Python config/client file
intentionally containing various types of sensitive information.
Used to test the CodeScanner.
"""

import os
import requests

# ── Hardcoded credentials ────────────────────────────────────────────────────

API_KEY     = "sk-proj-aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890"
SECRET_KEY  = "super_secret_key_do_not_share_xYz987"
password    = "Tr0ub4dor&3_MyS3cur3Pass"
ACCESS_TOKEN = "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234"

# ── Database connection strings ──────────────────────────────────────────────

DATABASE_URL    = "postgresql://admin:MySecretPass123@prod-db.example.com:5432/appdb"
REDIS_URL       = "redis://default:redispass99@cache.example.com:6379/0"
MONGO_URI       = "mongodb://dbuser:dbpassword@mongo.example.com:27017/mydb"

# ── Email / SMTP credentials ─────────────────────────────────────────────────

SMTP_HOST       = "smtp.gmail.com"
SMTP_USER       = "noreply@mycompany.com"
SMTP_PASSWORD   = "gmail_app_password_1234"

# ── IP addresses and URLs ────────────────────────────────────────────────────

SERVER_IP       = "192.168.1.100"
INTERNAL_IP     = "10.0.0.254"
WEBHOOK_URL     = "https://hooks.example.com/services/T00000/B00000/XXXX"

# ── Function call with keyword argument ─────────────────────────────────────

def get_openai_client():
    import openai
    return openai.OpenAI(
        api_key="sk-openai-test-key-abcdefghijklmnopqrst",
        organization="org-ABCDEFGHIJ1234567890",
    )

# ── Dict with sensitive keys ─────────────────────────────────────────────────

DB_CONFIG = {
    "host":     "prod-db.example.com",
    "port":     5432,
    "user":     "admin",
    "password": "anotherSecretPass!99",
    "database": "appdb",
}

AWS_CONFIG = {
    "aws_access_key_id":     "AKIAIOSFODNN7EXAMPLE",
    "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "region": "us-east-1",
}

# ── Comment with sensitive data ──────────────────────────────────────────────

# The staging API key is: api_key=AbCdEfGhIjKlMnOpQrSt12345
# SMTP password backup: password=BackupPass!2024
# Admin email: admin@example.com

# ── Hardcoded in a function ───────────────────────────────────────────────────

def connect_to_legacy_db():
    conn_str = "mssql://sa:LegacyPass1234@legacy-server.corp.com:1433/LegacyDB"
    return conn_str

# ── Environment variable with fallback (should flag the fallback) ────────────

STRIPE_KEY = os.environ.get("STRIPE_SECRET_KEY", "sk_live_AbCdEfGhIjKlMnOpQrSt")
SENDGRID   = os.environ.get("SENDGRID_API_KEY",  "SG.ABCdefGHIjklMNOpqrSTUvwx")
