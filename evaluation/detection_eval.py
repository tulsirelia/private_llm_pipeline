"""
Detection Evaluation Module
============================
Provides a hardcoded evaluation dataset of 20 prompts with known PII, runs
the PIIDetector against each, and computes per-entity-type and overall
Precision / Recall / F1 metrics.

Usage
-----
    python -m evaluation.detection_eval
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from detector.pii_detector import PIIDetector


# ── Evaluation Dataset ────────────────────────────────────────────────────────

class EvaluationDataset:
    """20 labelled test cases for PII detection evaluation."""

    TEST_CASES: List[Dict[str, Any]] = [
        {
            "id": 1,
            "prompt": "My name is Alice Johnson and I live in Seattle.",
            "expected": [{"type": "PERSON", "value": "Alice Johnson"}],
        },
        {
            "id": 2,
            "prompt": "Please contact me at alice.johnson@gmail.com for details.",
            "expected": [{"type": "EMAIL_ADDRESS", "value": "alice.johnson@gmail.com"}],
        },
        {
            "id": 3,
            "prompt": "Call me at +1-800-555-0199 anytime.",
            "expected": [{"type": "PHONE_NUMBER", "value": "+1-800-555-0199"}],
        },
        {
            "id": 4,
            "prompt": "My credit card number is 4111 1111 1111 1111.",
            "expected": [{"type": "CREDIT_CARD", "value": "4111 1111 1111 1111"}],
        },
        {
            "id": 5,
            "prompt": "My Bitcoin address is 1A1zP1eP5QGefi2DMPTfTL5SLmv7Divf Nf.",
            "expected": [{"type": "CRYPTO", "value": "1A1zP1eP5QGefi2DMPTfTL5SLmv7Divf"}],
        },
        {
            "id": 6,
            "prompt": "The server IP is 192.168.1.100.",
            "expected": [{"type": "IP_ADDRESS", "value": "192.168.1.100"}],
        },
        {
            "id": 7,
            "prompt": "Visit my website at https://www.alicejohnson.com/profile.",
            "expected": [{"type": "URL", "value": "https://www.alicejohnson.com/profile"}],
        },
        {
            "id": 8,
            "prompt": "My IBAN is GB29NWBK60161331926819.",
            "expected": [{"type": "IBAN_CODE", "value": "GB29NWBK60161331926819"}],
        },
        {
            "id": 9,
            "prompt": "My passport number is AB1234567.",
            "expected": [{"type": "NRP", "value": "AB1234567"}],
        },
        {
            "id": 10,
            "prompt": "Use api_key=ABCDEFGHIJKLMNOPQRSTU1234567 for authentication.",
            "expected": [{"type": "API_KEY", "value": "api_key=ABCDEFGHIJKLMNOPQRSTU1234567"}],
        },
        {
            "id": 11,
            "prompt": "Store the token: access_token=zXyWvUtSrQpOnMlKjIhGfEdCbA9876543210",
            "expected": [{"type": "API_KEY", "value": "access_token=zXyWvUtSrQpOnMlKjIhGfEdCbA9876543210"}],
        },
        {
            "id": 12,
            "prompt": "Login with password=SuperSecret!Pass99",
            "expected": [{"type": "PASSWORD", "value": "password=SuperSecret!Pass99"}],
        },
        {
            "id": 13,
            "prompt": "Set pwd=Tr0ub4dor&3 in the config file.",
            "expected": [{"type": "PASSWORD", "value": "pwd=Tr0ub4dor&3"}],
        },
        {
            "id": 14,
            "prompt": "Connect using postgresql://admin:password@db.company.com/mydb",
            "expected": [{"type": "DB_CONNECTION_STRING", "value": "postgresql://admin:password@db.company.com/mydb"}],
        },
        {
            "id": 15,
            "prompt": "Use mongodb://alice:s3cr3t@mongo.internal:27017/prod for the database.",
            "expected": [{"type": "DB_CONNECTION_STRING", "value": "mongodb://alice:s3cr3t@mongo.internal:27017/prod"}],
        },
        {
            "id": 16,
            "prompt": (
                "Hi, I am Bob Smith. Email me at bob.smith@company.org "
                "or call +44-20-7946-0958."
            ),
            "expected": [
                {"type": "PERSON",        "value": "Bob Smith"},
                {"type": "EMAIL_ADDRESS", "value": "bob.smith@company.org"},
                {"type": "PHONE_NUMBER",  "value": "+44-20-7946-0958"},
            ],
        },
        {
            "id": 17,
            "prompt": (
                "Deploy using secret_key=QwErTyUiOpAsdfGhJkLzXcVbNm098765 "
                "to mysql://devuser:devpass@localhost/staging"
            ),
            "expected": [
                {"type": "API_KEY",            "value": "secret_key=QwErTyUiOpAsdfGhJkLzXcVbNm098765"},
                {"type": "DB_CONNECTION_STRING","value": "mysql://devuser:devpass@localhost/staging"},
            ],
        },
        {
            "id": 18,
            "prompt": "My social security number links to name Carol White.",
            "expected": [{"type": "PERSON", "value": "Carol White"}],
        },
        {
            "id": 19,
            "prompt": "The attacker's IP was 10.0.0.45 and they used URL http://evil.example.com/payload.",
            "expected": [
                {"type": "IP_ADDRESS", "value": "10.0.0.45"},
                {"type": "URL",        "value": "http://evil.example.com/payload"},
            ],
        },
        {
            "id": 20,
            "prompt": (
                "Full record: Name=David Lee, Email=david.lee@acme.com, "
                "Phone=+1-415-555-7890, Card=5500 0000 0000 0004, "
                "passwd=Letme1n!"
            ),
            "expected": [
                {"type": "PERSON",        "value": "David Lee"},
                {"type": "EMAIL_ADDRESS", "value": "david.lee@acme.com"},
                {"type": "PHONE_NUMBER",  "value": "+1-415-555-7890"},
                {"type": "CREDIT_CARD",   "value": "5500 0000 0000 0004"},
                {"type": "PASSWORD",      "value": "passwd=Letme1n!"},
            ],
        },
    ]


# ── Evaluation Logic ──────────────────────────────────────────────────────────

def _detected_set(entities, text: str) -> List[Dict[str, str]]:
    """Convert RecognizerResult list → list of {type, value} dicts."""
    return [
        {"type": e.entity_type, "value": text[e.start:e.end]}
        for e in entities
    ]


def _match(detected: Dict, expected: Dict) -> bool:
    """
    A detected entity matches an expected one if types match AND the detected
    span *contains* the expected value (allowing for minor boundary differences).
    """
    if detected["type"] != expected["type"]:
        return False
    # The detected value should contain or be contained by the expected value
    det_val = detected["value"].strip()
    exp_val = expected["value"].strip()
    return exp_val in det_val or det_val in exp_val


def evaluate_detection(verbose: bool = True) -> Dict[str, Any]:
    """
    Run the PIIDetector against every test case and compute metrics.

    Returns a dict with per-type and overall precision/recall/F1.
    """
    detector = PIIDetector()
    dataset  = EvaluationDataset()

    per_type: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    overall = {"tp": 0, "fp": 0, "fn": 0}

    case_results = []

    for case in dataset.TEST_CASES:
        prompt   = case["prompt"]
        expected = case["expected"]
        entities = detector.detect(prompt)
        detected = _detected_set(entities, prompt)

        # Match detected → expected greedily
        matched_expected = set()
        matched_detected = set()

        for di, det in enumerate(detected):
            for ei, exp in enumerate(expected):
                if ei not in matched_expected and _match(det, exp):
                    matched_expected.add(ei)
                    matched_detected.add(di)
                    per_type[det["type"]]["tp"] += 1
                    overall["tp"] += 1
                    break

        # False Positives: detected but not matched
        for di, det in enumerate(detected):
            if di not in matched_detected:
                per_type[det["type"]]["fp"] += 1
                overall["fp"] += 1

        # False Negatives: expected but not matched
        for ei, exp in enumerate(expected):
            if ei not in matched_expected:
                per_type[exp["type"]]["fn"] += 1
                overall["fn"] += 1

        case_results.append({
            "id":       case["id"],
            "expected": expected,
            "detected": detected,
        })

    # ── Compute metrics ──────────────────────────────────────────────────────
    def _metrics(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    type_metrics = {t: _metrics(**counts) for t, counts in per_type.items()}
    overall_metrics = _metrics(**overall)

    if verbose:
        _print_results(type_metrics, overall_metrics)

    return {
        "per_type":     type_metrics,
        "overall":      overall_metrics,
        "case_results": case_results,
    }


def _print_results(type_metrics: dict, overall_metrics: dict) -> None:
    """Pretty-print evaluation results as a table."""
    col_w = [30, 10, 10, 10, 6, 6, 6]
    header = f"{'Entity Type':<{col_w[0]}} {'Precision':>{col_w[1]}} {'Recall':>{col_w[2]}} {'F1':>{col_w[3]}} {'TP':>{col_w[4]}} {'FP':>{col_w[5]}} {'FN':>{col_w[6]}}"
    sep    = "─" * sum(col_w + [len(col_w)])

    print(f"\n{'=' * len(sep)}")
    print("  PII DETECTION EVALUATION RESULTS")
    print(f"{'=' * len(sep)}")
    print(header)
    print(sep)

    for entity_type, m in sorted(type_metrics.items()):
        print(
            f"{entity_type:<{col_w[0]}} "
            f"{m['precision']:>{col_w[1]}.3f} "
            f"{m['recall']:>{col_w[2]}.3f} "
            f"{m['f1']:>{col_w[3]}.3f} "
            f"{m['tp']:>{col_w[4]}} "
            f"{m['fp']:>{col_w[5]}} "
            f"{m['fn']:>{col_w[6]}}"
        )

    print(sep)
    m = overall_metrics
    print(
        f"{'OVERALL':<{col_w[0]}} "
        f"{m['precision']:>{col_w[1]}.3f} "
        f"{m['recall']:>{col_w[2]}.3f} "
        f"{m['f1']:>{col_w[3]}.3f} "
        f"{m['tp']:>{col_w[4]}} "
        f"{m['fp']:>{col_w[5]}} "
        f"{m['fn']:>{col_w[6]}}"
    )
    print(f"{'=' * len(sep)}\n")


if __name__ == "__main__":
    evaluate_detection()
