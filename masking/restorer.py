"""
Restorer — replaces placeholders in the LLM response with original PII values.
"""

from __future__ import annotations

from typing import Dict


class Restorer:
    """Swap placeholders back to the original values using the mapping produced by Masker."""

    def restore(self, response_text: str, mapping: Dict[str, str]) -> str:
        """
        Parameters
        ----------
        response_text : Raw text returned by the LLM (may contain placeholders).
        mapping       : Dict of {placeholder: original_value} from Masker.mask().

        Returns
        -------
        Restored response with all placeholders substituted back.
        """
        if not mapping:
            return response_text

        restored = response_text
        for placeholder, original_value in mapping.items():
            restored = restored.replace(placeholder, original_value)

        return restored
