"""
PrivateLLMPipeline — orchestrates detection → masking → LLM → restoration.

Usage
-----
    from dotenv import load_dotenv
    load_dotenv()

    from pipeline import PrivateLLMPipeline
    pipeline = PrivateLLMPipeline()
    result = pipeline.run("My name is Alice and my email is alice@example.com")
    print(result["final_response"])
"""

from __future__ import annotations

import os
from typing import Any, Dict

from dotenv import load_dotenv

# Load .env before any module that reads env vars (e.g. LLMClient)
load_dotenv()

from detector.pii_detector import PIIDetector
from masking.masker import Masker
from masking.restorer import Restorer
from llm.llm_client import LLMClient

# ── ANSI colours for pretty terminal output ──────────────────────────────────
_CYAN   = "\033[96m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RESET  = "\033[0m"

def _header(step: str, colour: str = _CYAN) -> None:
    print(f"\n{colour}{'─' * 60}{_RESET}")
    print(f"{colour}{step}{_RESET}")
    print(f"{colour}{'─' * 60}{_RESET}")


class PrivateLLMPipeline:
    """End-to-end privacy-preserving LLM pipeline."""

    def __init__(self):
        self.detector = PIIDetector()
        self.masker   = Masker()
        self.restorer = Restorer()
        self.llm      = LLMClient()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, user_prompt: str) -> Dict[str, Any]:
        """
        Process *user_prompt* through the privacy pipeline.

        Steps
        -----
        1. Print & capture original prompt.
        2. Detect PII entities.
        3. Mask entities → build placeholder mapping.
        4. Send masked prompt to LLM.
        5. Restore placeholders in LLM response.

        Returns a dict with all intermediate values for evaluation / logging.
        """

        # ── [1] Original Prompt ──────────────────────────────────────────
        _header("[1] Original Prompt")
        print(user_prompt)

        # ── [2] Detected Entities ────────────────────────────────────────
        _header("[2] Detected Entities", _YELLOW)
        entities = self.detector.detect(user_prompt)
        if entities:
            for ent in entities:
                span = user_prompt[ent.start:ent.end]
                print(f"  {ent.entity_type:30s}  '{span}'  (score={ent.score:.2f})")
        else:
            print("  No PII detected.")

        # ── [3] Masked Prompt ────────────────────────────────────────────
        _header("[3] Masked Prompt", _YELLOW)
        masked_prompt, mapping = self.masker.mask(user_prompt, entities)
        print(masked_prompt)
        if mapping:
            print("\nMapping:")
            for placeholder, value in mapping.items():
                print(f"  {placeholder} → {value!r}")

        # ── [4] Raw LLM Response ─────────────────────────────────────────
        _header("[4] Raw LLM Response", _GREEN)
        raw_response = self.llm.query(masked_prompt)
        print(raw_response)

        # ── [5] Restored Final Response ──────────────────────────────────
        _header("[5] Restored Final Response", _GREEN)
        final_response = self.restorer.restore(raw_response, mapping)
        print(final_response)

        # ── Return detailed result dict ───────────────────────────────────
        return {
            "original_prompt":  user_prompt,
            "entities_detected": [
                {
                    "entity_type": e.entity_type,
                    "value":       user_prompt[e.start:e.end],
                    "start":       e.start,
                    "end":         e.end,
                    "score":       e.score,
                }
                for e in entities
            ],
            "masked_prompt":  masked_prompt,
            "mapping":        mapping,
            "raw_response":   raw_response,
            "final_response": final_response,
        }


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        prompt = (
            "Hi, my name is John Doe. You can reach me at johndoe@example.com "
            "or call me at +1-555-867-5309. My API key is api_key=AbCdEfGhIjKlMnOpQrSt123456 "
            "and the database is at postgresql://john:secret@db.example.com/prod."
        )

    pipeline = PrivateLLMPipeline()
    pipeline.run(prompt)
