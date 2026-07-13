"""
CodeScanner — AST + regex based PII scanner for source code files.

Supports: .py, .env, .json, .yaml/.yml, .js, .ts

For Python files: uses ast.parse() to find string literals and their
variable/kwarg context, then runs PIIDetector on each value.

For all files: also runs regex-based comment and line scanning.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from detector.pii_detector import PIIDetector


# ---------------------------------------------------------------------------
# Sensitive keyword fragments — matched as substrings of variable/kwarg names
# so that pwd1, db_password_prod, api_key_v2, user_password, etc. are caught.
# ---------------------------------------------------------------------------

# Each entry is (keyword_fragment, entity_type)
# Ordered most-specific first so the first match wins.
_SENSITIVE_FRAGMENTS: list[tuple[str, str]] = [
    # ── API / tokens ────────────────────────────────────────────
    ("api_key",        "API_KEY"),
    ("apikey",         "API_KEY"),
    ("secret_key",     "API_KEY"),
    ("secretkey",      "API_KEY"),
    ("access_token",   "API_KEY"),
    ("accesstoken",    "API_KEY"),
    ("auth_token",     "API_KEY"),
    ("authtoken",      "API_KEY"),
    ("private_key",    "API_KEY"),
    ("client_secret",  "API_KEY"),
    ("app_secret",     "API_KEY"),
    ("bearer",         "API_KEY"),
    ("token",          "API_KEY"),
    # ── Passwords ────────────────────────────────────────────────
    ("password",       "PASSWORD"),
    ("passwd",         "PASSWORD"),
    ("pwd",            "PASSWORD"),   # catches pwd1, mypwd, pwd_hash, etc.
    ("secret",         "PASSWORD"),
    ("smtp_pass",      "PASSWORD"),
    ("email_pass",     "PASSWORD"),
    # ── Database / connection ─────────────────────────────────────
    ("database_url",   "DB_CONNECTION_STRING"),
    ("db_url",         "DB_CONNECTION_STRING"),
    ("database_uri",   "DB_CONNECTION_STRING"),
    ("db_uri",         "DB_CONNECTION_STRING"),
    ("conn_string",    "DB_CONNECTION_STRING"),
    ("connection_str", "DB_CONNECTION_STRING"),
    ("dsn",            "DB_CONNECTION_STRING"),
]


def _match_sensitive_keyword(ctx: str) -> str | None:
    """
    Check if *ctx* (a variable or kwarg name) contains any sensitive
    keyword fragment as a substring.

    Returns the entity type (e.g. 'PASSWORD') if matched, else None.

    Examples that are NOW caught:
        pwd1          → contains 'pwd'      → PASSWORD
        db_password_prod → contains 'password' → PASSWORD
        api_key_v2    → contains 'api_key'  → API_KEY
        user_password → contains 'password' → PASSWORD
        myToken       → contains 'token'    → API_KEY  (lowercased first)
    """
    ctx_lower = ctx.lower()
    for fragment, entity_type in _SENSITIVE_FRAGMENTS:
        if fragment in ctx_lower:
            return entity_type
    return None

# DB connection string pattern — matches scheme://user:pass@host:port/db
_DB_CONN_RE = re.compile(
    r"((?:postgresql|mysql|mongodb|redis|sqlite|mssql|oracle)(?:\+\w+)?://"
    r")([^:@\s]+:[^@\s]+)(@[^\s'\"]+)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CodeFinding:
    """A single PII finding inside a source file."""
    line:        int           # 1-indexed line number
    col:         int           # 0-indexed column (char offset of the value start)
    context:     str           # variable name / kwarg name / "comment" / "literal"
    entity_type: str           # e.g. "API_KEY", "PASSWORD", "EMAIL_ADDRESS"
    original:    str           # the raw sensitive value
    score:       float         # confidence score (0.0 – 1.0)
    file:        str = ""      # populated by caller


# ---------------------------------------------------------------------------
# AST visitor for Python files
# ---------------------------------------------------------------------------

class _StringVisitor(ast.NodeVisitor):
    """
    Walks a Python AST and collects (string_value, context_name, lineno, col)
    for every string constant found in:
      - Simple assignments:    FOO = "value"
      - Dict literals:         {"key": "value"}
      - Keyword arguments:     func(key="value")
      - Augmented assignments: FOO += "value"
    """

    def __init__(self):
        self.entries: list[tuple[str, str, int, int]] = []
        # (value, context, lineno, col_offset)

    # Simple assignment: X = "value"
    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            ctx = self._name(target)
            self._collect(node.value, ctx)
        self.generic_visit(node)

    # Annotated assignment: x: str = "value"
    def visit_AnnAssign(self, node: ast.AnnAssign):
        ctx = self._name(node.target)
        if node.value:
            self._collect(node.value, ctx)
        self.generic_visit(node)

    # Keyword argument in function call: func(password="x")
    def visit_keyword(self, node: ast.keyword):
        ctx = node.arg or "kwarg"
        self._collect(node.value, ctx)
        self.generic_visit(node)

    # Dict literal: {"password": "value"}
    def visit_Dict(self, node: ast.Dict):
        for key, val in zip(node.keys, node.values):
            key_name = ""
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                key_name = key.value
            self._collect(val, key_name)
        self.generic_visit(node)

    def _collect(self, node: ast.expr, ctx: str):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            if val:
                self.entries.append((val, ctx.lower(), node.lineno, node.col_offset))

    @staticmethod
    def _name(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        return ""


# ---------------------------------------------------------------------------
# Main CodeScanner class
# ---------------------------------------------------------------------------

class CodeScanner:
    """
    Scans source files for PII in string literals, assignments,
    keyword arguments, dict keys, and comments.
    """

    def __init__(self, min_score: float = 0.5):
        self.min_score = min_score
        self._detector = PIIDetector()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan_file(self, path: Path) -> List[CodeFinding]:
        """Scan a single file and return a list of findings."""
        suffix = path.suffix.lower()
        source = path.read_text(encoding="utf-8", errors="replace")

        if suffix == ".py":
            findings = self._scan_python(source)
        elif suffix == ".env":
            findings = self._scan_dotenv(source)
        elif suffix in (".json",):
            findings = self._scan_json(source)
        elif suffix in (".yaml", ".yml"):
            findings = self._scan_yaml(source)
        elif suffix in (".js", ".ts", ".jsx", ".tsx"):
            findings = self._scan_js(source)
        else:
            findings = []

        for f in findings:
            f.file = str(path)
        return findings

    def scan_text(self, source: str, language: str = "python") -> List[CodeFinding]:
        """Scan raw source text directly (useful for API / pipeline integration)."""
        if language == "python":
            return self._scan_python(source)
        elif language == "env":
            return self._scan_dotenv(source)
        elif language in ("js", "ts", "javascript", "typescript"):
            return self._scan_js(source)
        else:
            return self._scan_generic_lines(source)

    # ------------------------------------------------------------------
    # Python scanner
    # ------------------------------------------------------------------

    def _scan_python(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []

        # 1. AST-based string literal scan
        try:
            tree = ast.parse(source)
            visitor = _StringVisitor()
            visitor.visit(tree)
            for value, ctx, lineno, col in visitor.entries:
                f = self._classify(value, ctx, lineno, col)
                if f:
                    findings.append(f)
        except SyntaxError:
            pass  # fall through to line-based scan

        # 2. Comment scan (#-prefixed lines)
        findings += self._scan_comments(source)

        return self._deduplicate(findings)

    # ------------------------------------------------------------------
    # .env scanner  (KEY=VALUE format)
    # ------------------------------------------------------------------

    def _scan_dotenv(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        for lineno, line in enumerate(source.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key   = key.strip().lower()
            value = value.strip().strip('"').strip("'")
            if not value:
                continue
            f = self._classify(value, key, lineno, col=len(key) + 1)
            if f:
                findings.append(f)
        return findings

    # ------------------------------------------------------------------
    # JSON scanner
    # ------------------------------------------------------------------

    def _scan_json(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        try:
            data = json.loads(source)
            self._walk_json(data, findings, lineno=1)
        except json.JSONDecodeError:
            pass
        return findings

    def _walk_json(self, node, findings: list, lineno: int, ctx: str = ""):
        if isinstance(node, dict):
            for k, v in node.items():
                self._walk_json(v, findings, lineno, ctx=str(k))
        elif isinstance(node, list):
            for item in node:
                self._walk_json(item, findings, lineno, ctx)
        elif isinstance(node, str) and node.strip():
            f = self._classify(node.strip(), ctx.lower(), lineno, col=0)
            if f:
                findings.append(f)

    # ------------------------------------------------------------------
    # YAML scanner (line-based key: value)
    # ------------------------------------------------------------------

    def _scan_yaml(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        _yaml_line = re.compile(r"^(\s*)(\w[\w\-\.]*)\s*:\s*[\"']?(.+?)[\"']?\s*$")
        for lineno, line in enumerate(source.splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            m = _yaml_line.match(line)
            if m:
                key   = m.group(2).lower()
                value = m.group(3).strip().strip('"').strip("'")
                if value:
                    f = self._classify(value, key, lineno, col=0)
                    if f:
                        findings.append(f)
        return findings

    # ------------------------------------------------------------------
    # JS / TS scanner (regex-based const/let/var + template literals)
    # ------------------------------------------------------------------

    def _scan_js(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        # const FOO = "value" or let foo = 'value'
        _assign = re.compile(
            r'(?:const|let|var)\s+(\w+)\s*=\s*["\']([^"\']+)["\']',
            re.IGNORECASE,
        )
        # key: "value" in object literals
        _obj_key = re.compile(
            r'["\']?(\w+)["\']?\s*:\s*["\']([^"\']+)["\']',
            re.IGNORECASE,
        )
        lines = source.splitlines()
        for lineno, line in enumerate(lines, 1):
            for pattern in (_assign, _obj_key):
                for m in pattern.finditer(line):
                    key, value = m.group(1).lower(), m.group(2).strip()
                    if value:
                        f = self._classify(value, key, lineno, col=m.start(2))
                        if f:
                            findings.append(f)
        findings += self._scan_comments(source, comment_prefix="//")
        return self._deduplicate(findings)

    # ------------------------------------------------------------------
    # Generic line scanner (fallback)
    # ------------------------------------------------------------------

    def _scan_generic_lines(self, source: str) -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        for lineno, line in enumerate(source.splitlines(), 1):
            detected = self._detector.detect(line)
            for r in detected:
                if r.score >= self.min_score:
                    findings.append(CodeFinding(
                        line=lineno, col=r.start,
                        context="line",
                        entity_type=r.entity_type,
                        original=line[r.start:r.end],
                        score=r.score,
                    ))
        return findings

    # ------------------------------------------------------------------
    # Comment scanner
    # ------------------------------------------------------------------

    def _scan_comments(self, source: str, comment_prefix: str = "#") -> List[CodeFinding]:
        findings: List[CodeFinding] = []
        for lineno, line in enumerate(source.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(comment_prefix):
                comment_text = stripped[len(comment_prefix):].strip()
                detected = self._detector.detect(comment_text)
                for r in detected:
                    if r.score >= self.min_score:
                        findings.append(CodeFinding(
                            line=lineno, col=r.start,
                            context="comment",
                            entity_type=r.entity_type,
                            original=comment_text[r.start:r.end],
                            score=r.score,
                        ))
        return findings

    # ------------------------------------------------------------------
    # Classification logic
    # ------------------------------------------------------------------

    def _classify(
        self, value: str, ctx: str, lineno: int, col: int
    ) -> Optional[CodeFinding]:
        """
        Given a string value and its variable/kwarg context name,
        return a CodeFinding if PII is detected, else None.

        Strategy:
          1. Check if context name is a known sensitive keyword
             -> if yes, assign the entity type directly (high confidence)
          2. Otherwise run Presidio on the value
          3. Check for DB connection strings (partial masking)
        """

        # --- DB connection string (check first, before other patterns) ---
        if _DB_CONN_RE.search(value):
            return CodeFinding(
                line=lineno, col=col, context=ctx,
                entity_type="DB_CONNECTION_STRING",
                original=value, score=0.95,
            )

        # --- Sensitive variable/kwarg name (substring match) ---
        # Catches: pwd1, db_password_prod, api_key_v2, myToken, user_password, etc.
        entity = _match_sensitive_keyword(ctx)
        if entity and len(value) >= 4:
            return CodeFinding(
                line=lineno, col=col, context=ctx,
                entity_type=entity,
                original=value, score=0.90,
            )

        # --- Presidio detection on the raw value ---
        detected = self._detector.detect(value)
        for r in detected:
            if r.score >= self.min_score:
                return CodeFinding(
                    line=lineno, col=col, context=ctx,
                    entity_type=r.entity_type,
                    original=value[r.start:r.end],
                    score=r.score,
                )

        return None

    # ------------------------------------------------------------------
    # Deduplication — same line + entity type
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate(findings: List[CodeFinding]) -> List[CodeFinding]:
        seen: set[tuple] = set()
        unique = []
        for f in findings:
            key = (f.line, f.entity_type, f.original)
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return sorted(unique, key=lambda x: x.line)
