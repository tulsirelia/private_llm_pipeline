"""
LLM Client — wraps the Groq API (llama-3.3-70b-versatile model).

Loads GROQ_API_KEY from the environment (via python-dotenv in pipeline.py /
api/main.py before this module is instantiated).
"""

import os
from groq import Groq


class LLMClient:
    """Thin wrapper around the Groq chat completions API."""

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set. "
                "Copy .env.example to .env and add your key. "
                "Get a free key at https://console.groq.com/keys"
            )
        self.client = Groq(api_key=api_key)
        self.model = "llama-3.3-70b-versatile"

    def query(self, sanitized_prompt: str) -> str:
        """
        Send *sanitized_prompt* to Groq and return the generated text.

        Any API-level exception is caught and returned as an error string so
        the pipeline can continue gracefully.
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": sanitized_prompt}],
            )
            return response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001
            return f"LLM Error: {exc}"
