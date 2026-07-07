"""
Dataset-Based PII Detection Evaluation
=======================================

Evaluates the PIIDetector against two public labelled datasets:

  1. AI4Privacy / pii-masking-200k  (HuggingFace, no auth required)
     Covers: PERSON, EMAIL_ADDRESS, PHONE_NUMBER, CREDIT_CARD,
             IP_ADDRESS, URL, IBAN_CODE, PASSWORD, NRP, and more.

  2. CoNLL-2003 NER  (HuggingFace, no auth required)
     Used specifically for PERSON detection quality.

Usage
-----
    # From the project root:
    python -m evaluation.dataset_eval

    # Custom sample size:
    python -m evaluation.dataset_eval --samples 1000

    # Skip CoNLL, run AI4Privacy only:
    python -m evaluation.dataset_eval --skip-conll

Results are printed as a table AND saved to:
    evaluation/results/dataset_eval_<timestamp>.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ── Allow running from project root ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from detector.pii_detector import PIIDetector

# ── Entity type mapping: AI4Privacy label → Presidio entity type ──────────────
AI4PRIVACY_LABEL_MAP: Dict[str, str] = {
    # Names
    "FIRSTNAME":        "PERSON",
    "LASTNAME":         "PERSON",
    "FULLNAME":         "PERSON",
    "NAME_STUDENT":     "PERSON",
    "USERNAME":         "PERSON",
    "PREFIX":           "PERSON",
    "SUFFIX":           "PERSON",
    # Contact
    "EMAIL":            "EMAIL_ADDRESS",
    "PHONE_NUM":        "PHONE_NUMBER",
    "PHONEIMEI":        "PHONE_NUMBER",
    # Financial
    "CREDIT_CARD":      "CREDIT_CARD",
    "IBAN":             "IBAN_CODE",
    "BITCOINADDRESS":   "CRYPTO",
    # Network
    "IP":               "IP_ADDRESS",
    "IPV4":             "IP_ADDRESS",
    "IPV6":             "IP_ADDRESS",
    "URL":              "URL",
    "DOMAIN":           "URL",
    # Credentials
    "PASSWORD":         "PASSWORD",
    "PASS":             "PASSWORD",
    # ID documents
    "PASSPORT":         "NRP",
    "SSN":              "NRP",
    "ID_NUM":           "NRP",
    "DRIVERLICENSE":    "NRP",
}

# CoNLL-2003 tag → Presidio
CONLL_LABEL_MAP: Dict[str, str] = {
    "PER": "PERSON",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _try_import_datasets():
    try:
        from datasets import load_dataset  # type: ignore
        return load_dataset
    except ImportError:
        print(
            "\n[ERROR] 'datasets' library not found.\n"
            "Install it with:  .venv\\Scripts\\python.exe -m pip install datasets==2.20.0\n"
        )
        sys.exit(1)


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """True if span A and span B overlap at all."""
    return a_start < b_end and b_start < a_end


def _compute_metrics(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def _print_table(
    title: str,
    subtitle: str,
    per_type: Dict[str, Dict],
    overall: Dict,
) -> None:
    """Print a formatted results table."""
    col = [30, 11, 11, 11, 6, 6, 6]
    hdr = (
        f"{'Entity Type':<{col[0]}} {'Precision':>{col[1]}} "
        f"{'Recall':>{col[2]}} {'F1':>{col[3]}} "
        f"{'TP':>{col[4]}} {'FP':>{col[5]}} {'FN':>{col[6]}}"
    )
    sep = "─" * (sum(col) + len(col))
    width = len(sep)

    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"  {subtitle}")
    print(f"{'=' * width}")
    print(hdr)
    print(sep)

    for etype, m in sorted(per_type.items()):
        print(
            f"{etype:<{col[0]}} {m['precision']:>{col[1]}.3f} "
            f"{m['recall']:>{col[2]}.3f} {m['f1']:>{col[3]}.3f} "
            f"{m['tp']:>{col[4]}} {m['fp']:>{col[5]}} {m['fn']:>{col[6]}}"
        )

    print(sep)
    print(
        f"{'OVERALL':<{col[0]}} {overall['precision']:>{col[1]}.3f} "
        f"{overall['recall']:>{col[2]}.3f} {overall['f1']:>{col[3]}.3f} "
        f"{overall['tp']:>{col[4]}} {overall['fp']:>{col[5]}} {overall['fn']:>{col[6]}}"
    )
    print(f"{'=' * width}\n")


def _save_results(filename: str, data: dict) -> None:
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Results saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# AI4Privacy Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def _extract_ai4privacy_entities(row: dict) -> List[Dict]:
    """
    Extract gold PII spans from an AI4Privacy row.

    Actual schema:
      row["source_text"]  — plain text string
      row["privacy_mask"] — list of dicts:
                            {"value": str, "label": str, "start": int, "end": int}
    """
    source_text  = row.get("source_text", "")
    privacy_mask = row.get("privacy_mask", [])

    if not source_text or not privacy_mask:
        return []

    gold: List[Dict] = []
    for span in privacy_mask:
        label         = span.get("label", "")
        presidio_type = AI4PRIVACY_LABEL_MAP.get(label)
        if not presidio_type:
            continue
        start = span.get("start", 0)
        end   = span.get("end",   0)
        if end > start:
            gold.append({
                "type":  presidio_type,
                "start": start,
                "end":   end,
                "value": span.get("value", source_text[start:end]),
            })
    return gold


def evaluate_ai4privacy(detector: PIIDetector, n_samples: int = 500) -> Dict[str, Any]:
    """Run evaluation on AI4Privacy dataset."""
    load_dataset = _try_import_datasets()

    print(f"\n[AI4Privacy] Loading dataset (first {n_samples} samples)…")
    try:
        ds = load_dataset(
            "ai4privacy/pii-masking-200k",
            split=f"train[:{n_samples}]",
            trust_remote_code=True,
        )
    except Exception as e:
        print(f"  [WARN] Could not load ai4privacy/pii-masking-200k: {e}")
        print("  Trying alternative config name 'english'…")
        try:
            ds = load_dataset(
                "ai4privacy/pii-masking-200k",
                "english",
                split=f"train[:{n_samples}]",
                trust_remote_code=True,
            )
        except Exception as e2:
            print(f"  [ERROR] Failed to load dataset: {e2}")
            return {}

    print(f"  Loaded {len(ds)} rows. Running detection…")

    # Debug: show available columns on first run
    if len(ds) > 0:
        print(f"  Dataset columns: {list(ds[0].keys())}")

    per_type: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    overall = {"tp": 0, "fp": 0, "fn": 0}
    total_entities = 0

    for idx, row in enumerate(ds):
        # Use source_text (actual AI4Privacy schema)
        text = row.get("source_text", "")
        if not text:
            continue

        gold_entities  = _extract_ai4privacy_entities(row)
        total_entities += len(gold_entities)

        # Run detector
        try:
            detected = detector.detect(text)
        except Exception:
            continue

        detected_list = [
            {"type": e.entity_type, "start": e.start, "end": e.end}
            for e in detected
        ]

        # Match detected ↔ gold greedily by overlap
        matched_gold     = set()
        matched_detected = set()

        for di, det in enumerate(detected_list):
            for gi, gold in enumerate(gold_entities):
                if gi in matched_gold:
                    continue
                if det["type"] != gold["type"]:
                    continue
                if _spans_overlap(det["start"], det["end"], gold["start"], gold["end"]):
                    matched_gold.add(gi)
                    matched_detected.add(di)
                    per_type[det["type"]]["tp"] += 1
                    overall["tp"] += 1
                    break

        # FP: detected but not matched
        for di, det in enumerate(detected_list):
            if di not in matched_detected:
                per_type[det["type"]]["fp"] += 1
                overall["fp"] += 1

        # FN: gold but not matched
        for gi, gold in enumerate(gold_entities):
            if gi not in matched_gold:
                per_type[gold["type"]]["fn"] += 1
                overall["fn"] += 1

        if (idx + 1) % 100 == 0:
            print(f"  … {idx + 1}/{n_samples} rows processed")

    type_metrics    = {t: _compute_metrics(**c) for t, c in per_type.items()}
    overall_metrics = _compute_metrics(**overall)

    _print_table(
        "PII DETECTION — AI4Privacy Dataset Evaluation",
        f"Samples: {n_samples}  |  Total gold entities: {total_entities}",
        type_metrics,
        overall_metrics,
    )

    return {
        "dataset":         "ai4privacy/pii-masking-200k",
        "samples":         n_samples,
        "total_entities":  total_entities,
        "per_type":        type_metrics,
        "overall":         overall_metrics,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CoNLL-2003 Evaluation (PERSON only)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_conll(detector: PIIDetector, n_samples: int = 500) -> Dict[str, Any]:
    """Run PERSON detection evaluation on CoNLL-2003 (via eriktks mirror)."""
    load_dataset = _try_import_datasets()

    print(f"\n[CoNLL-2003] Loading dataset (first {n_samples} samples)…")
    # eriktks/conll2003 is a public HuggingFace mirror of CoNLL-2003
    for repo in ("eriktks/conll2003", "conll2003"):
        try:
            ds = load_dataset(repo, split=f"validation[:{n_samples}]",
                              trust_remote_code=True)
            print(f"  Loaded from '{repo}': {len(ds)} rows. Running PERSON detection…")
            break
        except Exception as e:
            print(f"  [WARN] Could not load '{repo}': {e}")
    else:
        print("  [ERROR] Could not load any CoNLL-2003 source. Skipping.")
        return {}

    # CoNLL NER tag IDs: 0=O, 1=B-PER, 2=I-PER, 3=B-ORG, ...
    PER_B, PER_I = 1, 2

    tp = fp = fn = 0
    total_entities = 0

    for idx, row in enumerate(ds):
        tokens   = row["tokens"]
        ner_tags = row["ner_tags"]
        text     = " ".join(tokens)

        # Build character-level gold PERSON spans
        token_starts = []
        pos = 0
        for tok in tokens:
            token_starts.append(pos)
            pos += len(tok) + 1

        gold_persons: List[Tuple[int, int]] = []
        i = 0
        while i < len(ner_tags):
            if ner_tags[i] == PER_B:
                start = token_starts[i]
                end   = token_starts[i] + len(tokens[i])
                j = i + 1
                while j < len(ner_tags) and ner_tags[j] == PER_I:
                    end = token_starts[j] + len(tokens[j])
                    j += 1
                gold_persons.append((start, end))
                total_entities += 1
                i = j
            else:
                i += 1

        # Detect
        try:
            detected = [
                e for e in detector.detect(text)
                if e.entity_type == "PERSON"
            ]
        except Exception:
            continue

        matched_gold     = set()
        matched_detected = set()

        for di, det in enumerate(detected):
            for gi, (gs, ge) in enumerate(gold_persons):
                if gi in matched_gold:
                    continue
                if _spans_overlap(det.start, det.end, gs, ge):
                    matched_gold.add(gi)
                    matched_detected.add(di)
                    tp += 1
                    break

        fp += sum(1 for di in range(len(detected)) if di not in matched_detected)
        fn += sum(1 for gi in range(len(gold_persons)) if gi not in matched_gold)

        if (idx + 1) % 100 == 0:
            print(f"  … {idx + 1}/{n_samples} rows processed")

    metrics = _compute_metrics(tp, fp, fn)
    type_metrics = {"PERSON": metrics}

    _print_table(
        "PERSON DETECTION — CoNLL-2003 Validation Set",
        f"Samples: {n_samples}  |  Total gold PERSON entities: {total_entities}",
        type_metrics,
        metrics,
    )

    return {
        "dataset":        "conll2003",
        "samples":        n_samples,
        "total_entities": total_entities,
        "per_type":       type_metrics,
        "overall":        metrics,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PII detection against public datasets."
    )
    parser.add_argument(
        "--samples", type=int, default=500,
        help="Number of samples to evaluate per dataset (default: 500)"
    )
    parser.add_argument(
        "--skip-conll", action="store_true",
        help="Skip the CoNLL-2003 evaluation"
    )
    parser.add_argument(
        "--skip-ai4privacy", action="store_true",
        help="Skip the AI4Privacy evaluation"
    )
    args = parser.parse_args()

    print("\n[*] Initialising PII Detector (loading spaCy en_core_web_lg)...")
    detector = PIIDetector()
    print("  [OK] Detector ready.\n")

    results = {
        "timestamp": datetime.now().isoformat(),
        "samples_per_dataset": args.samples,
    }

    t0 = time.time()

    if not args.skip_ai4privacy:
        results["ai4privacy"] = evaluate_ai4privacy(detector, args.samples)

    if not args.skip_conll:
        results["conll2003"] = evaluate_conll(detector, args.samples)

    elapsed = time.time() - t0
    print(f"\n⏱  Total evaluation time: {elapsed:.1f}s")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _save_results(f"dataset_eval_{timestamp}.json", results)


if __name__ == "__main__":
    main()
