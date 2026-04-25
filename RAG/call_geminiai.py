import os
import sys
import time
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from log_setup import setup_logger

load_dotenv()

class GeminiLLM:
    def __init__(self, model_name='gemini-2.0-flash'): # Using latest flash by default
        self.logger = setup_logger(__name__)
        self.model_name = model_name
        self.input_tokens = 0
        self.output_tokens = 0
        
        # New client initialization for google-genai
        self.client = genai.Client(api_key=os.getenv('GOOGLE_API_KEY'))

        self.system_instruction = (
            "You are an expert evaluator. Verify the response accuracy based strictly "
            "on the provided page data. Score 1-10. Rewrite if score < 6. No hallucinations."
        )

        # Config with Strict JSON Schema
        self.config = types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "score": {"type": "NUMBER"},
                    "answer": {"type": "STRING"}
                },
                "required": ["score", "answer"]
            }
        )

    def gemini_cost(self):
        # Gemini 2.0 Flash pricing (Estimates)
        price_per_input_token = 0.00000010 
        price_per_output_token = 0.00000040
        return round((self.input_tokens * price_per_input_token) + (self.output_tokens * price_per_output_token), 6)

    def summary_score_rewrite(self, page_data, query, response):
        user_prompt = f"Data:\n{page_data}\n\nQuery:\n{query}\n\nResponse:\n{response}"
        
        tries = 0
        while tries < 3:
            try:
                self.logger.info(f"Generating content (Attempt {tries+1})")
                res = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=self.config
                )
                
                # Usage metadata in the new SDK
                self.input_tokens += res.usage_metadata.prompt_token_count
                self.output_tokens += res.usage_metadata.candidates_token_count
                
                return json.loads(res.text), self.gemini_cost()

            except Exception as e:
                self.logger.error(f"Gemini error: {e}")
                tries += 1
                time.sleep(5 * tries)
        
        return {"score": 0, "answer": "LLM Failure"}, 0