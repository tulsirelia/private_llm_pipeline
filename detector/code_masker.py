"""
CodeMasker — rewrites source files, replacing sensitive values with "***".

For DB connection strings, masks only user:password as <CREDENTIALS>
while preserving scheme, host, port, and database name.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from detector.code_scanner import CodeFinding

# DB connection string: scheme://user:pass@host:port/db
_DB_CONN_RE = re.compile(
    r"((?:postgresql|mysql|mongodb|redis|sqlite|mssql|oracle)(?:\+\w+)?://"
    r")([^:@\s\"']+:[^@\s\"']+)(@[^\s\"']+)",
    re.IGNORECASE,
)


class CodeMasker:
    """
    Takes a source file (str) and a list of CodeFindings,
    returns the masked source and a summary of replacements made.
    """

    MASK = "***"

    def mask(self, source: str, findings: List[CodeFinding]) -> tuple[str, int]:
        """
        Apply masking to *source* for all findings.

        Returns
        -------
        (masked_source: str, n_replacements: int)
        """
        if not findings:
            return source, 0

        lines = source.splitlines(keepends=True)
        n_replaced = 0

        for finding in findings:
            line_idx = finding.line - 1   # convert to 0-indexed
            if line_idx < 0 or line_idx >= len(lines):
                continue

            original_line = lines[line_idx]
            masked_line   = self._mask_in_line(original_line, finding)

            if masked_line != original_line:
                lines[line_idx] = masked_line
                n_replaced += 1

        return "".join(lines), n_replaced

    def mask_file(self, path: Path, findings: List[CodeFinding],
                  output_path: Path | None = None) -> tuple[str, int]:
        """
        Read *path*, apply masking, write to *output_path* (or overwrite).

        Returns (masked_source, n_replacements).
        """
        source = path.read_text(encoding="utf-8", errors="replace")
        masked, n = self.mask(source, findings)

        out = output_path or path
        out.write_text(masked, encoding="utf-8")
        return masked, n

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _mask_in_line(self, line: str, finding: CodeFinding) -> str:
        """Replace the sensitive value in a single line."""

        if finding.entity_type == "DB_CONNECTION_STRING":
            return self._mask_db_conn(line)

        original = finding.original
        if not original or original not in line:
            return line

        # Replace only the sensitive value, not the whole line.
        # Use str.replace with count=1 to replace first occurrence only
        # (avoids replacing the same value appearing twice on same line).
        return line.replace(original, self.MASK, 1)

    @staticmethod
    def _mask_db_conn(line: str) -> str:
        """
        Mask only the user:password portion of a DB connection string.

        Before: postgresql://admin:secret@prod.db.com:5432/mydb
        After:  postgresql://<CREDENTIALS>@prod.db.com:5432/mydb
        """
        return _DB_CONN_RE.sub(r"\1<CREDENTIALS>\3", line)
