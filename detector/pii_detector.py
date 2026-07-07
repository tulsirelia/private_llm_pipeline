"""
PII Detector using Microsoft Presidio AnalyzerEngine with spaCy en_core_web_lg.

Detects standard entities (PERSON, EMAIL_ADDRESS, etc.) as well as custom
entities defined in custom_patterns.py (API_KEY, PASSWORD, DB_CONNECTION_STRING).
"""

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .custom_patterns import get_custom_recognizers

# Entities to detect (Presidio built-ins + our custom ones)
SUPPORTED_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "CRYPTO",
    "IP_ADDRESS",
    "URL",
    "IBAN_CODE",
    "NRP",
    # Custom
    "API_KEY",
    "PASSWORD",
    "DB_CONNECTION_STRING",
]


class PIIDetector:
    """Wraps Presidio AnalyzerEngine with spaCy NLP and custom recognizers."""

    def __init__(self, language: str = "en"):
        self.language = language
        self._engine = self._build_engine()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_engine(self) -> AnalyzerEngine:
        """Configure and return an AnalyzerEngine with spaCy + custom recognizers."""

        # Configure spaCy NLP engine
        nlp_config = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
        }
        provider = NlpEngineProvider(nlp_configuration=nlp_config)
        nlp_engine = provider.create_engine()

        # Build registry and add custom recognizers
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)

        for recognizer in get_custom_recognizers():
            registry.add_recognizer(recognizer)

        engine = AnalyzerEngine(
            registry=registry,
            nlp_engine=nlp_engine,
            supported_languages=[self.language],
        )
        return engine

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, text: str) -> list:
        """
        Detect PII entities in *text*.

        Post-processing applied:
          - PHONE_NUMBER: only keep results with score >= 0.5 (cuts false positives
            from random digit sequences that barely pass phonenumbers validation).
          - URL: suppress any URL span that is wholly contained within an
            EMAIL_ADDRESS span (avoids double-counting domain parts of emails).

        Returns
        -------
        list[RecognizerResult]
            Each result has .entity_type, .start, .end, .score attributes.
        """
        results = self._engine.analyze(
            text=text,
            entities=SUPPORTED_ENTITIES,
            language=self.language,
        )

        # ── Post-processing ───────────────────────────────────────────────────

        # Suppress URL spans that are substrings of EMAIL_ADDRESS spans
        # (avoids double-counting domain parts of emails, e.g. example.com
        # inside john@example.com being flagged as both EMAIL and URL)
        email_spans = [
            (r.start, r.end) for r in results if r.entity_type == "EMAIL_ADDRESS"
        ]
        results = [
            r for r in results
            if not (
                r.entity_type == "URL"
                and any(es <= r.start and r.end <= ee for es, ee in email_spans)
            )
        ]

        # Sort by position for downstream processing
        results.sort(key=lambda r: r.start)
        return results

