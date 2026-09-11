import os
import time
import logging
from dataclasses import dataclass
from typing import Optional, Iterator

from groq import Groq, RateLimitError, APITimeoutError
from google import genai

logger = logging.getLogger(__name__)

GROQ_TIMEOUT_SECONDS = 30
GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "groq/compound",
]
GEMINI_MODEL = "gemini-2.5-flash"
MAX_RETRIES = 3


@dataclass
class LLMResponse:
    text: str
    provider: str
    fell_back: bool


class LLMClient:
    def __init__(self, groq_api_key: Optional[str] = None, gemini_api_key: Optional[str] = None):
        self._groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        self._gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")

        if not self._groq_api_key:
            logger.warning("GROQ_API_KEY not set")
        if not self._gemini_api_key:
            logger.warning("GEMINI_API_KEY not set")

        self._groq = None
        self._gemini = None

        if self._groq_api_key:
            self._groq = Groq(api_key=self._groq_api_key, timeout=GROQ_TIMEOUT_SECONDS)
        if self._gemini_api_key:
            self._gemini = genai.Client(
                api_key=self._gemini_api_key,
                http_options={"timeout": 30000}
            )

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        if self._groq:
            for attempt in range(MAX_RETRIES):
                try:
                    text = self._call_groq(prompt, system_prompt)
                    return LLMResponse(text=text, provider="groq", fell_back=False)
                except (RateLimitError, APITimeoutError) as e:
                    logger.warning(f"Groq attempt {attempt + 1} failed: {e}")
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(2 ** attempt)
                    else:
                        logger.warning("All Groq attempts failed")

        if self._gemini:
            try:
                text = self._call_gemini(prompt, system_prompt)
                return LLMResponse(text=text, provider="gemini", fell_back=True)
            except Exception as e:
                logger.error(f"Gemini failed: {e}")

        raise RuntimeError("All LLM providers failed")

    def generate_stream(self, prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        if self._groq:
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                stream = self._groq.chat.completions.create(
                    model=GROQ_MODELS[0],
                    messages=messages,
                    stream=True
                )

                for chunk in stream:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                return
            except Exception as e:
                logger.warning(f"Streaming with Groq failed: {e}")

        if self._gemini:
            try:
                text = self._call_gemini(prompt, system_prompt)
                yield text
                return
            except Exception as e:
                logger.error(f"Streaming with Gemini failed: {e}")

        raise RuntimeError("No streaming provider available")

    def _call_groq(self, prompt: str, system_prompt: Optional[str]) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        for model in GROQ_MODELS:
            try:
                response = self._groq.chat.completions.create(
                    model=model,
                    messages=messages,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.warning(f"Groq model {model} failed: {e}")
                continue

        raise RuntimeError("All Groq models failed")

    def _call_gemini(self, prompt: str, system_prompt: Optional[str]) -> str:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        response = self._gemini.models.generate_content(
            model=GEMINI_MODEL,
            contents=full_prompt,
        )

        if not response.text:
            raise RuntimeError("Gemini returned empty response")

        return response.text
