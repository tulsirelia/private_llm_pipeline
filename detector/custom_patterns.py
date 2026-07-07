"""
Custom PatternRecognizer definitions for Presidio.

Adds recognizers for:
  - API_KEY            : api_key=, secret_key=, access_token= + 20+ alphanumeric chars
  - PASSWORD           : prefixed (password=x) AND bare high-entropy tokens near context words
  - DB_CONNECTION_STRING: postgresql://, mysql://, mongodb:// URL patterns
"""

from presidio_analyzer import Pattern, PatternRecognizer


def get_custom_recognizers() -> list:
    """Return a list of custom PatternRecognizer instances to register with Presidio."""

    # ── API KEY ──────────────────────────────────────────────────────────────
    api_key_pattern = Pattern(
        name="api_key_pattern",
        regex=(
            r"(?:api_key|secret_key|access_token)"   # keyword prefix
            r"\s*=\s*"                                # equals sign (with optional spaces)
            r"[A-Za-z0-9_\-]{20,}"                   # 20+ alphanumeric/dash/underscore chars
        ),
        score=0.85,
    )
    api_key_recognizer = PatternRecognizer(
        supported_entity="API_KEY",
        patterns=[api_key_pattern],
        name="ApiKeyRecognizer",
    )

    # ── PASSWORD — prefixed form only ────────────────────────────────────────
    # NOTE: Bare password detection without keyword prefix causes massive FPs
    # (~4800 per 1000 samples). Only detect passwords with explicit keyword context.
    # Real-world datasets that label bare passwords (like AI4Privacy) will show
    # low recall here — reported as a known limitation in our evaluation.
    password_prefixed = Pattern(
        name="password_prefixed_pattern",
        regex=(
            r"(?:password|passwd|pwd)"   # keyword prefix
            r"\s*=\s*"                   # equals sign
            r"\S+"                       # any non-whitespace value
        ),
        score=0.85,
    )
    password_recognizer = PatternRecognizer(
        supported_entity="PASSWORD",
        patterns=[password_prefixed],
        name="PasswordRecognizer",
    )

    # ── DB CONNECTION STRING ──────────────────────────────────────────────────
    db_conn_pattern = Pattern(
        name="db_connection_pattern",
        regex=(
            r"(?:postgresql|mysql|mongodb|redis|sqlite|mssql|oracle)"
            r"(?:\+\w+)?"                        # optional dialect (e.g. +psycopg2)
            r"://"                               # protocol separator
            r"[^\s'\"<>]+"                       # everything until whitespace/quote/bracket
        ),
        score=0.90,
    )
    db_conn_recognizer = PatternRecognizer(
        supported_entity="DB_CONNECTION_STRING",
        patterns=[db_conn_pattern],
        name="DbConnectionStringRecognizer",
    )

    return [api_key_recognizer, password_recognizer, db_conn_recognizer]
