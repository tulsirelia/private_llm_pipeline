"""
Synthetic PII Evaluation — Custom Entity Types
===============================================

Evaluates the PIIDetector's regex-based custom recognizers
(API_KEY, PASSWORD, DB_CONNECTION_STRING) using Faker-generated
sentences with known ground-truth PII spans.

Each entity type gets N synthetic sentences (default 300 each).
Metrics computed: Precision, Recall, F1.

Usage
-----
    python -m evaluation.synthetic_eval
    python -m evaluation.synthetic_eval --samples 500
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from faker import Faker
from detector.pii_detector import PIIDetector

fake = Faker()
Faker.seed(42)
random.seed(42)

# ── Results directory ─────────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).parent / "results"


# ─────────────────────────────────────────────────────────────────────────────
# Sentence Generators
# Each returns (sentence_text, pii_value, pii_start, pii_end)
# ─────────────────────────────────────────────────────────────────────────────

def _rand_alphanum(length: int = 24) -> str:
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(random.choices(chars, k=length))


def _rand_alphanum_with_special(length: int = 16) -> str:
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*"
    return "".join(random.choices(chars, k=length))


# ── API_KEY templates ─────────────────────────────────────────────────────────
_API_KEY_KEYWORDS = ["api_key", "secret_key", "access_token"]
_API_KEY_TEMPLATES = [
    "Use {kw}={val} to authenticate.",
    "Set {kw}={val} in your config file.",
    "Your integration key is {kw}={val}.",
    "Configure the client with {kw}={val}.",
    "Pass {kw}={val} as an environment variable.",
    "The service requires {kw}={val} for access.",
    "Export {kw}={val} before running the script.",
    "Add {kw}={val} to your .env file.",
]

def _gen_api_key_sample() -> Tuple[str, str, int, int]:
    kw  = random.choice(_API_KEY_KEYWORDS)
    val = _rand_alphanum(random.randint(20, 32))
    pii = f"{kw}={val}"
    tmpl = random.choice(_API_KEY_TEMPLATES)
    sentence = tmpl.format(kw=kw, val=val)
    start = sentence.index(pii)
    return sentence, pii, start, start + len(pii)


# ── PASSWORD templates ────────────────────────────────────────────────────────
_PASS_KEYWORDS = ["password", "passwd", "pwd"]
_PASS_TEMPLATES = [
    "Login with {kw}={val} to access the system.",
    "Set {kw}={val} in the configuration.",
    "Your default {kw}={val} should be changed.",
    "Use {kw}={val} for the admin account.",
    "The database {kw}={val} was exposed in the log.",
    "Remember to update {kw}={val} regularly.",
    "Credentials: username=admin, {kw}={val}.",
]

def _gen_password_sample() -> Tuple[str, str, int, int]:
    kw  = random.choice(_PASS_KEYWORDS)
    val = _rand_alphanum_with_special(random.randint(8, 20))
    pii = f"{kw}={val}"
    tmpl = random.choice(_PASS_TEMPLATES)
    sentence = tmpl.format(kw=kw, val=val)
    start = sentence.index(pii)
    return sentence, pii, start, start + len(pii)


# ── DB_CONNECTION_STRING templates ────────────────────────────────────────────
_DB_SCHEMES = ["postgresql", "mysql", "mongodb", "redis", "mssql"]
_DB_TEMPLATES = [
    "Connect to the database using {pii}.",
    "The app uses {pii} as its data source.",
    "Set DATABASE_URL={pii} in production.",
    "Migration failed for {pii}.",
    "Backup target: {pii}.",
    "Connection string: {pii}",
    "Verify access to {pii} before deploying.",
]

def _gen_db_connection_sample() -> Tuple[str, str, int, int]:
    scheme = random.choice(_DB_SCHEMES)
    user   = fake.user_name()
    passwd = fake.password(length=10, special_chars=False)
    host   = fake.domain_name()
    port   = {"postgresql": 5432, "mysql": 3306, "mongodb": 27017,
               "redis": 6379, "mssql": 1433}[scheme]
    db     = fake.word()
    pii    = f"{scheme}://{user}:{passwd}@{host}:{port}/{db}"
    tmpl   = random.choice(_DB_TEMPLATES)
    sentence = tmpl.format(pii=pii)
    start = sentence.index(pii)
    return sentence, pii, start, start + len(pii)


# ── Standard PII generators (for completeness) ────────────────────────────────

def _gen_email_sample() -> Tuple[str, str, int, int]:
    email = fake.email()
    templates = [
        f"Please contact me at {email}.",
        f"Send the report to {email} by EOD.",
        f"My email address is {email}.",
        f"Reach out to {email} for details.",
    ]
    sentence = random.choice(templates)
    start = sentence.index(email)
    return sentence, email, start, start + len(email)


def _gen_phone_sample() -> Tuple[str, str, int, int]:
    # Use Faker's phone_number() which produces valid, recognisable formats
    # rather than numerify() which produces random digits that fail libphonenumbers validation
    phone = fake.numerify("+1-201-###-####")   # 201 = valid NJ area code
    templates = [
        f"Call me at {phone} anytime.",
        f"My phone number is {phone}.",
        f"Reach me at {phone} for support.",
        f"Contact {phone} to schedule a meeting.",
    ]
    sentence = random.choice(templates)
    start = sentence.index(phone)
    return sentence, phone, start, start + len(phone)


def _gen_ip_sample() -> Tuple[str, str, int, int]:
    ip = fake.ipv4()
    templates = [
        f"The server IP address is {ip}.",
        f"Block traffic from {ip} immediately.",
        f"Allow connections from {ip} in the firewall.",
        f"The attacker's IP was {ip}.",
    ]
    sentence = random.choice(templates)
    start = sentence.index(ip)
    return sentence, ip, start, start + len(ip)


# ── Registry ──────────────────────────────────────────────────────────────────
GENERATORS = {
    "API_KEY":             (_gen_api_key_sample,     "API_KEY"),
    "PASSWORD":            (_gen_password_sample,    "PASSWORD"),
    "DB_CONNECTION_STRING":(_gen_db_connection_sample, "DB_CONNECTION_STRING"),
    "EMAIL_ADDRESS":       (_gen_email_sample,        "EMAIL_ADDRESS"),
    "PHONE_NUMBER":        (_gen_phone_sample,        "PHONE_NUMBER"),
    "IP_ADDRESS":          (_gen_ip_sample,           "IP_ADDRESS"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Span helpers
# ─────────────────────────────────────────────────────────────────────────────

def _spans_overlap(a_start, a_end, b_start, b_end) -> bool:
    return a_start < b_end and b_start < a_end


def _compute_metrics(tp, fp, fn):
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_synthetic(detector: PIIDetector, n_samples: int = 300) -> Dict[str, Any]:
    """
    Generate n_samples sentences per entity type, run detector, compute metrics.
    """
    per_type: Dict[str, Dict[str, int]] = {
        etype: {"tp": 0, "fp": 0, "fn": 0}
        for etype in GENERATORS
    }
    overall = {"tp": 0, "fp": 0, "fn": 0}

    print(f"\n[Synthetic Eval] Generating {n_samples} samples × {len(GENERATORS)} entity types…\n")

    for etype, (gen_fn, presidio_type) in GENERATORS.items():
        tp = fp = fn = 0
        print(f"  Testing {etype:30s}", end="", flush=True)

        for _ in range(n_samples):
            sentence, pii_value, gold_start, gold_end = gen_fn()

            try:
                entities = detector.detect(sentence)
            except Exception:
                fn += 1
                continue

            # Check if detector found a matching span
            matched = False
            for e in entities:
                if e.entity_type == presidio_type and _spans_overlap(
                    e.start, e.end, gold_start, gold_end
                ):
                    matched = True
                    break

            if matched:
                tp += 1
            else:
                fn += 1

            # Count FP: any detected entity of this type that doesn't overlap gold
            for e in entities:
                if e.entity_type == presidio_type and not _spans_overlap(
                    e.start, e.end, gold_start, gold_end
                ):
                    fp += 1

        per_type[etype] = {"tp": tp, "fp": fp, "fn": fn}
        overall["tp"] += tp
        overall["fp"] += fp
        overall["fn"] += fn

        m = _compute_metrics(tp, fp, fn)
        print(f"  F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
              f"(TP={tp} FP={fp} FN={fn})")

    type_metrics    = {t: _compute_metrics(**c) for t, c in per_type.items()}
    overall_metrics = _compute_metrics(**overall)

    # ── Print summary table ───────────────────────────────────────────────────
    col = [30, 11, 11, 11, 6, 6, 6]
    hdr = (
        f"{'Entity Type':<{col[0]}} {'Precision':>{col[1]}} "
        f"{'Recall':>{col[2]}} {'F1':>{col[3]}} "
        f"{'TP':>{col[4]}} {'FP':>{col[5]}} {'FN':>{col[6]}}"
    )
    sep = "─" * (sum(col) + len(col))
    width = len(sep)

    print(f"\n{'=' * width}")
    print("  PII DETECTION — Synthetic Data Evaluation")
    print(f"  {n_samples} samples per entity type  |  "
          f"{n_samples * len(GENERATORS)} total sentences")
    print(f"{'=' * width}")
    print(hdr)
    print(sep)

    for etype, m in sorted(type_metrics.items()):
        print(
            f"{etype:<{col[0]}} {m['precision']:>{col[1]}.3f} "
            f"{m['recall']:>{col[2]}.3f} {m['f1']:>{col[3]}.3f} "
            f"{m['tp']:>{col[4]}} {m['fp']:>{col[5]}} {m['fn']:>{col[6]}}"
        )
    print(sep)
    m = overall_metrics
    print(
        f"{'OVERALL':<{col[0]}} {m['precision']:>{col[1]}.3f} "
        f"{m['recall']:>{col[2]}.3f} {m['f1']:>{col[3]}.3f} "
        f"{m['tp']:>{col[4]}} {m['fp']:>{col[5]}} {m['fn']:>{col[6]}}"
    )
    print(f"{'=' * width}\n")

    return {
        "dataset":          "synthetic_faker",
        "samples_per_type": n_samples,
        "entity_types":     list(GENERATORS.keys()),
        "per_type":         type_metrics,
        "overall":          overall_metrics,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Save + CLI
# ─────────────────────────────────────────────────────────────────────────────

def _save_results(filename: str, data: dict) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / filename
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Results saved → {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PII detection on Faker-generated synthetic data."
    )
    parser.add_argument(
        "--samples", type=int, default=300,
        help="Sentences per entity type (default: 300)"
    )
    args = parser.parse_args()

    print("\n🔍 Initialising PII Detector…")
    detector = PIIDetector()
    print("  ✓ Ready.\n")

    t0 = time.time()
    results = evaluate_synthetic(detector, args.samples)
    elapsed = time.time() - t0

    results["timestamp"] = datetime.now().isoformat()
    print(f"⏱  Total time: {elapsed:.1f}s")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    _save_results(f"synthetic_eval_{ts}.json", results)


if __name__ == "__main__":
    main()
