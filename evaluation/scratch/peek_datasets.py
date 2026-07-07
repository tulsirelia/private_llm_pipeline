"""Quick script to print first 5 rows of each dataset."""
import json
from datasets import load_dataset

# ── AI4Privacy ────────────────────────────────────────────────────────────────
print("=" * 70)
print("AI4PRIVACY — first 5 rows")
print("=" * 70)
ds = load_dataset("ai4privacy/pii-masking-200k", split="train[:5]", trust_remote_code=True)
for i, row in enumerate(ds):
    print(f"\n--- Row {i+1} ---")
    print(f"source_text  : {row['source_text']}")
    print(f"target_text  : {row['target_text']}")
    masks = row.get("privacy_mask", [])
    for m in masks:
        print(f"  [{m.get('label','?')}] '{m.get('value','')}' @ {m.get('start')}-{m.get('end')}")

# ── CoNLL-2003 ────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("CoNLL-2003 (eriktks mirror) — first 5 rows")
print("=" * 70)
ds2 = load_dataset("eriktks/conll2003", split="validation[:5]", trust_remote_code=True)
tag_names = ds2.features["ner_tags"].feature.names
for i, row in enumerate(ds2):
    text = " ".join(row["tokens"])
    tags = [tag_names[t] for t in row["ner_tags"]]
    entities = [(tok, tag) for tok, tag in zip(row["tokens"], tags) if tag != "O"]
    print(f"\n--- Row {i+1} ---")
    print(f"text     : {text}")
    print(f"entities : {entities}")

# ── Synthetic (Faker) ─────────────────────────────────────────────────────────
print()
print("=" * 70)
print("SYNTHETIC (Faker-generated) — 5 examples per entity type")
print("=" * 70)
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
from faker import Faker
from evaluation.synthetic_eval import (
    _gen_api_key_sample, _gen_password_sample, _gen_db_connection_sample,
    _gen_email_sample, _gen_phone_sample, _gen_ip_sample,
)
Faker.seed(99); random.seed(99)
generators = {
    "API_KEY":              _gen_api_key_sample,
    "PASSWORD":             _gen_password_sample,
    "DB_CONNECTION_STRING": _gen_db_connection_sample,
    "EMAIL_ADDRESS":        _gen_email_sample,
    "PHONE_NUMBER":         _gen_phone_sample,
    "IP_ADDRESS":           _gen_ip_sample,
}
for etype, fn in generators.items():
    print(f"\n  [{etype}]")
    for j in range(5):
        sentence, pii, start, end = fn()
        print(f"    {j+1}. {sentence}")
        print(f"       PII='{pii}' @ chars {start}-{end}")
