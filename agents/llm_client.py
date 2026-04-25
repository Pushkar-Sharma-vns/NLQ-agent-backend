"""
agents/llm_client.py
====================
Unified LLM interface for OpenAI and Gemini.

Usage
-----
from agents.llm_client import LLMClient

client = LLMClient()                    # uses LLM_PROVIDER from settings
client = LLMClient(provider="gemini")   # override at call site

text = client.chat(
    system="You are ...",
    user="...",
    json_mode=True,     # True → force JSON output
    temperature=0.0,
)
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from log_setup import setup_logger
from settings import GEMINI_MODEL, LLM_PROVIDER, OPENAI_MODEL

load_dotenv()
logger = setup_logger(__name__)


class LLMClient:
    """
    Thin wrapper that exposes a single .chat() method for both OpenAI and Gemini.

    Provider resolution order:
      1. `provider` argument passed to __init__
      2. LLM_PROVIDER env var / settings.py  (default: "openai")
    """

    def __init__(self, provider: str = None):
        self.provider = (provider or LLM_PROVIDER).lower()
        if self.provider not in ("openai", "gemini"):
            raise ValueError(f"Unknown LLM provider '{self.provider}'. Use 'openai' or 'gemini'.")
        logger.info(f"LLMClient initialised with provider='{self.provider}'")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def chat(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """
        Send a system + user message and return the raw text response.

        Args:
            system:      System / instruction prompt.
            user:        User message / main prompt.
            json_mode:   If True, instruct the model to return valid JSON only.
            temperature: Sampling temperature (0.0 = deterministic).

        Returns:
            The model's text response as a string.
        """
        if self.provider == "openai":
            return self._chat_openai(system, user, json_mode, temperature)
        return self._chat_gemini(system, user, json_mode, temperature)

    # ------------------------------------------------------------------
    # OpenAI backend
    # ------------------------------------------------------------------

    def _chat_openai(self, system: str, user: str, json_mode: bool, temperature: float) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        kwargs = dict(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        logger.info(f"OpenAI call: model={OPENAI_MODEL}  json_mode={json_mode}")
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Gemini backend
    # ------------------------------------------------------------------

    def _chat_gemini(self, system: str, user: str, json_mode: bool, temperature: float) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

        config_kwargs = dict(
            system_instruction=system,
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_budget=0),  # disable thinking / fast mode
        )
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)

        logger.info(f"Gemini call: model={GEMINI_MODEL}  json_mode={json_mode}")
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user,
            config=config,
        )
        return response.text
