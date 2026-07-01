"""
Unit tests for the private_llm_pipeline.

Run with:
    pytest tests/test_pipeline.py -v

The OpenAI / Gemini API is mocked so no real credentials are needed.
"""

from __future__ import annotations

import sys
import os
from unittest.mock import MagicMock, patch

import pytest

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.pii_detector import PIIDetector
from masking.masker import Masker
from masking.restorer import Restorer


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def detector():
    """Shared PIIDetector instance (spaCy model loaded once per test session)."""
    return PIIDetector()


@pytest.fixture
def masker():
    return Masker()


@pytest.fixture
def restorer():
    return Restorer()


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — Email detection
# ─────────────────────────────────────────────────────────────────────────────

def test_email_detection(detector):
    """PII detector should detect an email address in the prompt."""
    prompt = "Please send the report to john.doe@example.com by Friday."
    entities = detector.detect(prompt)
    entity_types = [e.entity_type for e in entities]
    assert "EMAIL_ADDRESS" in entity_types, (
        f"Expected EMAIL_ADDRESS in detected entities, got: {entity_types}"
    )
    # Verify the exact span value
    email_entities = [e for e in entities if e.entity_type == "EMAIL_ADDRESS"]
    email_values = [prompt[e.start:e.end] for e in email_entities]
    assert any("john.doe@example.com" in v for v in email_values), (
        f"Expected 'john.doe@example.com' in detected email values, got: {email_values}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — Phone number detection
# ─────────────────────────────────────────────────────────────────────────────

def test_phone_number_detection(detector):
    """PII detector should detect a phone number in the prompt."""
    prompt = "You can reach me at +1-415-555-2671."
    entities = detector.detect(prompt)
    entity_types = [e.entity_type for e in entities]
    assert "PHONE_NUMBER" in entity_types, (
        f"Expected PHONE_NUMBER in detected entities, got: {entity_types}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — Masking replaces detected entity with placeholder
# ─────────────────────────────────────────────────────────────────────────────

def test_masking_replaces_entity(detector, masker):
    """Masker should replace the detected email with a [EMAIL_ADDRESS_1] placeholder."""
    prompt = "Contact alice@example.com for support."
    entities = detector.detect(prompt)

    masked_text, mapping = masker.mask(prompt, entities)

    # The email should no longer appear verbatim
    assert "alice@example.com" not in masked_text, (
        "Original email should have been removed from masked text."
    )
    # A placeholder of the correct format should be present
    assert "[EMAIL_ADDRESS_1]" in masked_text or any(
        "EMAIL_ADDRESS" in k for k in mapping
    ), "Expected an EMAIL_ADDRESS placeholder in the masked text."
    # Mapping should record the original value
    assert any("alice@example.com" in v for v in mapping.values()), (
        "Mapping should contain the original email value."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Restoration swaps placeholder back
# ─────────────────────────────────────────────────────────────────────────────

def test_restoration_swaps_placeholder(restorer):
    """Restorer should replace all placeholders with their original values."""
    mapping = {
        "[PERSON_1]":        "Alice Johnson",
        "[EMAIL_ADDRESS_1]": "alice@example.com",
    }
    llm_response = (
        "Dear [PERSON_1], your query was received. "
        "A confirmation was sent to [EMAIL_ADDRESS_1]."
    )
    restored = restorer.restore(llm_response, mapping)

    assert "Alice Johnson" in restored,       "PERSON_1 placeholder not restored."
    assert "alice@example.com" in restored,   "EMAIL_ADDRESS_1 placeholder not restored."
    assert "[PERSON_1]" not in restored,      "PERSON_1 placeholder should have been removed."
    assert "[EMAIL_ADDRESS_1]" not in restored, "EMAIL_ADDRESS_1 placeholder should have been removed."


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Full pipeline with PERSON + EMAIL + API_KEY (LLM mocked)
# ─────────────────────────────────────────────────────────────────────────────

def test_full_pipeline_with_mock_llm(detector, masker, restorer):
    """
    End-to-end pipeline test: detect PII, mask it, call (mocked) LLM, restore.
    The LLM is mocked to return the masked prompt back verbatim so we can verify
    full round-trip restoration.
    """
    prompt = (
        "My name is John Smith. Reach me at john.smith@company.com. "
        "My API key is api_key=ABCDE12345FGHIJ67890KL"
    )

    # Step 1: Detect PII
    entities = detector.detect(prompt)
    entity_types = {e.entity_type for e in entities}

    assert "PERSON" in entity_types or "EMAIL_ADDRESS" in entity_types, (
        f"Expected at least PERSON or EMAIL_ADDRESS detected, got: {entity_types}"
    )
    assert "API_KEY" in entity_types, (
        f"Expected API_KEY detected, got: {entity_types}"
    )

    # Step 2: Mask
    masked_text, mapping = masker.mask(prompt, entities)

    # Ensure none of the original PII appears in masked text
    assert "john.smith@company.com" not in masked_text
    assert "api_key=ABCDE12345FGHIJ67890KL" not in masked_text

    # Step 3: Mock LLM — echo back the masked prompt
    mock_response = f"Here is what I received: {masked_text}"

    # Step 4: Restore
    restored = restorer.restore(mock_response, mapping)

    # Original values should be back
    assert "john.smith@company.com" in restored, (
        "Email should have been restored in the final response."
    )
    assert "ABCDE12345FGHIJ67890KL" in restored, (
        "API key value should have been restored in the final response."
    )

    # No placeholders should remain
    for placeholder in mapping:
        assert placeholder not in restored, (
            f"Placeholder {placeholder} was not fully restored."
        )
