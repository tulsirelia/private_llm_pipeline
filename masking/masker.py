"""
Masker — replaces detected PII entities with deterministic placeholders.

Rules
-----
* Placeholder format : [ENTITY_TYPE_N]  (e.g. [PERSON_1], [EMAIL_1])
* Counter N is per entity *type*, starting at 1.
* If the *same span value* appears more than once it reuses the same placeholder
  (so the LLM sees consistent tokens).
* Overlapping spans are handled by processing entities in *reverse* position
  order so earlier offsets remain valid after each substitution.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


class Masker:
    """Replace PII spans with labelled placeholders and record the mapping."""

    def mask(
        self,
        text: str,
        entities: list,
    ) -> Tuple[str, Dict[str, str]]:
        """
        Parameters
        ----------
        text     : Original user prompt.
        entities : List of RecognizerResult objects from PIIDetector.detect().

        Returns
        -------
        masked_text : Text with all PII replaced by placeholders.
        mapping     : Dict mapping placeholder → original value.
                      e.g. {"[PERSON_1]": "Alice", "[EMAIL_1]": "alice@example.com"}
        """

        if not entities:
            return text, {}

        # ── De-duplicate overlapping spans ──────────────────────────────────
        # Keep the highest-score entity when spans overlap.
        entities = _resolve_overlaps(entities)

        # ── Sort in reverse start-position order so we can replace safely ───
        entities_desc = sorted(entities, key=lambda e: e.start, reverse=True)

        mapping: Dict[str, str] = {}          # placeholder → original value
        value_to_placeholder: Dict[str, str] = {}  # original value → placeholder
        type_counters: Dict[str, int] = {}    # entity_type → current counter

        masked = text
        for entity in entities_desc:
            original_value = text[entity.start : entity.end]

            # Reuse placeholder if we have already seen this exact value
            if original_value in value_to_placeholder:
                placeholder = value_to_placeholder[original_value]
            else:
                entity_type = entity.entity_type
                counter = type_counters.get(entity_type, 0) + 1
                type_counters[entity_type] = counter
                placeholder = f"[{entity_type}_{counter}]"
                mapping[placeholder] = original_value
                value_to_placeholder[original_value] = placeholder

            # Substitute in the (still-original-indexed) string working backwards
            masked = masked[: entity.start] + placeholder + masked[entity.end :]

        return masked, mapping


# ── Helper ──────────────────────────────────────────────────────────────────

def _resolve_overlaps(entities: list) -> list:
    """
    Remove overlapping entities, keeping the one with the higher score.
    Input entities may be in any order; output is sorted by start position.
    """
    # Sort by start, then by descending score for tie-breaking
    sorted_entities = sorted(entities, key=lambda e: (e.start, -e.score))
    resolved: list = []
    last_end = -1

    for entity in sorted_entities:
        if entity.start >= last_end:
            resolved.append(entity)
            last_end = entity.end
        else:
            # Overlap: keep the one with higher score
            if entity.score > resolved[-1].score:
                resolved[-1] = entity
                last_end = entity.end

    return resolved
