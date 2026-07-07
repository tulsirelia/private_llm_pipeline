"""
Evaluation Report Generator
============================

Reads the latest JSON result files from evaluation/results/ and produces
publication-ready output in three formats:

  1. LaTeX (booktabs)  — paste directly into any IEEE / ACL / ACM paper
  2. Markdown table    — for README / GitHub / Obsidian
  3. Plain text        — for quick terminal review

Usage
-----
    python -m evaluation.report_generator                  # uses latest result files
    python -m evaluation.report_generator --json path.json # specific file
    python -m evaluation.report_generator --format latex   # latex only
    python -m evaluation.report_generator --format md      # markdown only
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


RESULTS_DIR = Path(__file__).parent / "results"

# Order and display names for entity types in the paper table
ENTITY_ORDER = [
    ("EMAIL_ADDRESS",         "Email Address"),
    ("IP_ADDRESS",            "IP Address"),
    ("IBAN_CODE",             "IBAN Code"),
    ("CREDIT_CARD",           "Credit Card"),
    ("CRYPTO",                "Cryptocurrency"),
    ("PERSON",                "Person Name"),
    ("URL",                   "URL"),
    ("PHONE_NUMBER",          "Phone Number"),
    ("PASSWORD",              "Password"),
    ("NRP",                   "Nat. Reg. Number"),
    # Custom
    ("API_KEY",               "API Key"),
    ("DB_CONNECTION_STRING",  "DB Conn. String"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _latest_file(prefix: str) -> Path | None:
    """Return most recently modified file matching prefix in RESULTS_DIR."""
    files = sorted(RESULTS_DIR.glob(f"{prefix}*.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _fmt(value: float | None, decimals: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{decimals}f}"


def _bold_latex(value: float, threshold: float = 0.9) -> str:
    s = _fmt(value)
    return f"\\textbf{{{s}}}" if value >= threshold else s


def _get_rows(per_type: dict) -> list[tuple]:
    """Return ordered list of (display_name, P, R, F1) for known entity types."""
    rows = []
    for key, label in ENTITY_ORDER:
        if key in per_type:
            m = per_type[key]
            rows.append((label, m["precision"], m["recall"], m["f1"],
                         m["tp"], m["fp"], m["fn"]))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX output
# ─────────────────────────────────────────────────────────────────────────────

LATEX_HEADER = r"""\usepackage{booktabs}   % Required in preamble"""

def _latex_table(title: str, caption: str, label: str,
                 rows: list, overall: dict, note: str = "") -> str:
    lines = [
        r"\begin{table}[!ht]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        r"  \begin{tabular}{lrrr}",
        r"    \toprule",
        r"    \textbf{Entity Type} & \textbf{Prec.} & \textbf{Rec.} & \textbf{F1} \\",
        r"    \midrule",
    ]
    for display, p, r, f1, *_ in rows:
        p_s  = _bold_latex(p)
        r_s  = _bold_latex(r)
        f1_s = _bold_latex(f1)
        lines.append(f"    {display} & {p_s} & {r_s} & {f1_s} \\\\")

    lines += [
        r"    \midrule",
        f"    \\textbf{{Overall}} & "
        f"\\textbf{{{_fmt(overall['precision'])}}} & "
        f"\\textbf{{{_fmt(overall['recall'])}}} & "
        f"\\textbf{{{_fmt(overall['f1'])}}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
    ]
    if note:
        lines.append(f"  \\vspace{{2pt}}")
        lines.append(f"  {{\\small \\textit{{{note}}}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Markdown output
# ─────────────────────────────────────────────────────────────────────────────

def _markdown_table(title: str, rows: list, overall: dict,
                    samples: int, total_entities: int) -> str:
    lines = [
        f"### {title}",
        f"*Samples: {samples} | Gold entities: {total_entities}*",
        "",
        "| Entity Type | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for display, p, r, f1, tp, fp, fn in rows:
        lines.append(f"| {display} | {_fmt(p)} | {_fmt(r)} | {_fmt(f1)} "
                     f"| {tp} | {fp} | {fn} |")
    o = overall
    lines.append(
        f"| **Overall** | **{_fmt(o['precision'])}** | **{_fmt(o['recall'])}** | "
        f"**{_fmt(o['f1'])}** | **{o['tp']}** | **{o['fp']}** | **{o['fn']}** |"
    )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(
    dataset_json: Path | None = None,
    synthetic_json: Path | None = None,
    fmt: str = "all",
) -> None:

    dataset_json  = dataset_json  or _latest_file("dataset_eval")
    synthetic_json = synthetic_json or _latest_file("synthetic_eval")

    output_dir = RESULTS_DIR
    output_dir.mkdir(exist_ok=True)

    latex_parts = [
        "% ─────────────────────────────────────────────────────────────────",
        "% Auto-generated by evaluation/report_generator.py",
        f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "% Add to preamble: " + LATEX_HEADER,
        "% ─────────────────────────────────────────────────────────────────",
        "",
    ]
    md_parts = [
        "# PII Detection Evaluation Results",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
    ]

    # ── AI4Privacy + CoNLL dataset results ───────────────────────────────────
    if dataset_json and dataset_json.exists():
        data = json.loads(dataset_json.read_text(encoding="utf-8"))

        if "ai4privacy" in data and data["ai4privacy"]:
            ai = data["ai4privacy"]
            rows = _get_rows(ai.get("per_type", {}))
            overall = ai["overall"]
            samples = ai.get("samples", "?")
            total   = ai.get("total_entities", "?")

            # LaTeX
            latex_parts.append(
                _latex_table(
                    title="AI4Privacy",
                    caption=(
                        "PII detection performance on the AI4Privacy benchmark "
                        f"({samples} samples, {total} labelled entities). "
                        "Bold values indicate F1 $\\geq$ 0.90."
                    ),
                    label="tab:ai4privacy",
                    rows=rows,
                    overall=overall,
                    note=f"Evaluated on {samples} samples from ai4privacy/pii-masking-200k.",
                )
            )
            latex_parts.append("")

            # Markdown
            md_parts.append(
                _markdown_table("AI4Privacy Benchmark", rows, overall, samples, total)
            )
            md_parts.append("")

        if "conll2003" in data and data["conll2003"]:
            conll = data["conll2003"]
            rows  = _get_rows(conll.get("per_type", {}))
            overall = conll["overall"]
            samples = conll.get("samples", "?")
            total   = conll.get("total_entities", "?")

            latex_parts.append(
                _latex_table(
                    title="CoNLL-2003",
                    caption=(
                        "PERSON entity detection on the CoNLL-2003 validation set "
                        f"({samples} samples, {total} PERSON entities)."
                    ),
                    label="tab:conll2003",
                    rows=rows,
                    overall=overall,
                )
            )
            latex_parts.append("")

            md_parts.append(
                _markdown_table("CoNLL-2003 — PERSON Detection", rows, overall, samples, total)
            )
            md_parts.append("")

    # ── Synthetic results ─────────────────────────────────────────────────────
    if synthetic_json and synthetic_json.exists():
        data = json.loads(synthetic_json.read_text(encoding="utf-8"))
        rows  = _get_rows(data.get("per_type", {}))
        overall = data["overall"]
        n = data.get("samples_per_type", "?")
        types = len(data.get("entity_types", []))

        latex_parts.append(
            _latex_table(
                title="Synthetic",
                caption=(
                    "Detection performance on Faker-generated synthetic data "
                    f"({n} samples per entity type, {types} types). "
                    "Validates regex-based custom recognisers under controlled conditions."
                ),
                label="tab:synthetic",
                rows=rows,
                overall=overall,
                note=f"{n} samples per type generated with Python Faker library.",
            )
        )
        latex_parts.append("")

        md_parts.append(
            _markdown_table("Synthetic (Faker) Dataset", rows, overall,
                            n * types if isinstance(n, int) else "?",
                            n * types if isinstance(n, int) else "?")
        )
        md_parts.append("")

    # ── Save + print ──────────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if fmt in ("latex", "all"):
        latex_path = output_dir / f"results_{ts}.tex"
        latex_path.write_text("\n".join(latex_parts), encoding="utf-8")
        print(f"\n{'=' * 60}")
        print("LATEX OUTPUT")
        print(f"{'=' * 60}")
        print("\n".join(latex_parts))
        print(f"\n✓ Saved → {latex_path}")

    if fmt in ("md", "all"):
        md_path = output_dir / f"results_{ts}.md"
        md_path.write_text("\n".join(md_parts), encoding="utf-8")
        print(f"\n{'=' * 60}")
        print("MARKDOWN OUTPUT")
        print(f"{'=' * 60}")
        print("\n".join(md_parts))
        print(f"\n✓ Saved → {md_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate conference-ready tables from evaluation JSON results."
    )
    parser.add_argument("--dataset-json",   type=Path, default=None,
                        help="Path to dataset_eval JSON (default: latest)")
    parser.add_argument("--synthetic-json", type=Path, default=None,
                        help="Path to synthetic_eval JSON (default: latest)")
    parser.add_argument("--format", choices=["latex", "md", "all"],
                        default="all", help="Output format (default: all)")
    args = parser.parse_args()

    generate_report(
        dataset_json=args.dataset_json,
        synthetic_json=args.synthetic_json,
        fmt=args.format,
    )


if __name__ == "__main__":
    main()
