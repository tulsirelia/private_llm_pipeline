#!/usr/bin/env python
"""
code_scan.py — CLI for scanning source files for PII.

Usage
-----
    # Scan a single file (report only)
    python code_scan.py myfile.py

    # Scan and save masked version
    python code_scan.py myfile.py --output myfile_masked.py

    # Scan an entire directory recursively
    python code_scan.py ./myproject/ --recursive

    # Only report, no file written
    python code_scan.py myfile.py --report-only

    # Change confidence threshold (default 0.5)
    python code_scan.py myfile.py --min-score 0.7

    # Scan specific file types
    python code_scan.py ./project/ --recursive --ext .py .env
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent))

from detector.code_scanner import CodeScanner, CodeFinding
from detector.code_masker  import CodeMasker

# Supported extensions
SUPPORTED_EXTENSIONS = {".py", ".env", ".json", ".yaml", ".yml", ".js", ".ts", ".jsx", ".tsx"}


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(findings: list[CodeFinding], filepath: str, total_lines: int) -> None:
    width = 62
    print()
    print("=" * width)
    print(f"  CODE PII SCAN REPORT")
    print(f"  File : {filepath}")
    print(f"  Lines: {total_lines}  |  Findings: {len(findings)}")
    print("=" * width)

    if not findings:
        print("  [OK] No sensitive values detected.")
        print("=" * width)
        return

    for f in findings:
        ctx_display = f.context[:18] if f.context else "literal"
        orig_display = (f.original[:42] + "...") if len(f.original) > 45 else f.original
        print(
            f"\n  Line {f.line:>4}  |  context : {ctx_display}\n"
            f"           |  type    : {f.entity_type}\n"
            f"           |  score   : {f.score:.2f}\n"
            f"           |  value   : \"{orig_display}\"\n"
            f"           |  masked  : \"{'***' if f.entity_type != 'DB_CONNECTION_STRING' else '<CREDENTIALS> (in URL)'}\""
        )

    print()
    print("-" * width)
    print(f"  Total findings: {len(findings)}")
    print("=" * width)


# ---------------------------------------------------------------------------
# Single file scan
# ---------------------------------------------------------------------------

def scan_file(
    path: Path,
    scanner: CodeScanner,
    masker: CodeMasker,
    output: Path | None,
    report_only: bool,
) -> int:
    """Scan one file. Returns number of findings."""
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"[ERROR] Cannot read {path}: {e}")
        return 0

    total_lines = source.count("\n") + 1
    findings    = scanner.scan_file(path)

    print_report(findings, str(path), total_lines)

    if findings and not report_only:
        out_path = output or path.with_stem(path.stem + "_masked")
        masked, n = masker.mask(source, findings)
        out_path.write_text(masked, encoding="utf-8")
        print(f"\n  [SAVED] Masked file -> {out_path}  ({n} value(s) replaced)")

    return len(findings)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan source files for sensitive PII and mask them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("target", type=Path,
                        help="File or directory to scan.")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output file path (single-file mode only).")
    parser.add_argument("--recursive", "-r", action="store_true",
                        help="Recursively scan a directory.")
    parser.add_argument("--report-only", action="store_true",
                        help="Print report only; do not write masked files.")
    parser.add_argument("--min-score", type=float, default=0.5,
                        help="Minimum confidence score to report (default: 0.5).")
    parser.add_argument("--ext", nargs="+", default=None,
                        help="File extensions to include (e.g. --ext .py .env).")
    args = parser.parse_args()

    extensions = set(args.ext) if args.ext else SUPPORTED_EXTENSIONS

    print("\n[*] Loading PII Detector (spaCy en_core_web_lg)...")
    scanner = CodeScanner(min_score=args.min_score)
    masker  = CodeMasker()
    print("    Detector ready.\n")

    target: Path = args.target

    # ── Single file ───────────────────────────────────────────────────────────
    if target.is_file():
        if target.suffix.lower() not in extensions:
            print(f"[WARN] Extension '{target.suffix}' not supported. "
                  f"Supported: {sorted(extensions)}")
            sys.exit(1)
        total = scan_file(target, scanner, masker, args.output, args.report_only)
        sys.exit(0 if total == 0 else 1)

    # ── Directory ─────────────────────────────────────────────────────────────
    if target.is_dir():
        pattern = "**/*" if args.recursive else "*"
        files   = [
            p for p in target.glob(pattern)
            if p.is_file() and p.suffix.lower() in extensions
            and ".venv" not in p.parts
            and ".git"  not in p.parts
        ]

        if not files:
            print(f"[INFO] No supported files found in {target}")
            sys.exit(0)

        print(f"[INFO] Scanning {len(files)} file(s) in {target}\n")
        total_findings = 0

        for f in sorted(files):
            total_findings += scan_file(f, scanner, masker, None, args.report_only)

        print(f"\n[DONE] {len(files)} file(s) scanned | "
              f"{total_findings} finding(s) total")
        sys.exit(0 if total_findings == 0 else 1)

    print(f"[ERROR] {target} is not a file or directory.")
    sys.exit(1)


if __name__ == "__main__":
    main()
