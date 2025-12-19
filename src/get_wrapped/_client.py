import os
from urllib.parse import urlparse

import requests

MODEL_API_URL = os.getenv("MODEL_API_URL")
MODEL_API_KEY = os.getenv("MODEL_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")  # Optional, use provider default if None


def _is_local_endpoint(url: str) -> bool:
    """Check if URL points to a local/Ollama endpoint."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    return (
        hostname in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
        or hostname.endswith(".local")
        or "ollama" in url.lower()
    )


def _validate_config() -> None:
    """Validate configuration, allowing optional API key for local endpoints."""
    if not MODEL_API_URL:
        raise RuntimeError("MODEL_API_URL must be set.")

    if not _is_local_endpoint(MODEL_API_URL) and not MODEL_API_KEY:
        raise RuntimeError(
            "MODEL_API_KEY must be set for remote endpoints. "
            "For local endpoints (localhost, Ollama), API key is optional."
        )


def call_model(prompt: str) -> str:
    """
    Call LLM using provider inferred from the URL.

    Supported providers:
    - OpenAI: URLs containing 'openai.com'
    - Anthropic: URLs containing 'anthropic.com'
    - Ollama/Local: localhost, 127.0.0.1, or URLs containing 'ollama'

    Local endpoints use OpenAI-compatible API format and don't require API keys.
    """
    _validate_config()
    url = MODEL_API_URL.lower()

    if "openai.com" in url:
        return _call_openai(prompt)
    elif "anthropic.com" in url:
        return _call_anthropic(prompt)
    elif _is_local_endpoint(MODEL_API_URL):
        return _call_ollama(prompt)
    else:
        raise ValueError(
            f"Cannot determine LLM provider from URL: {MODEL_API_URL}. "
            "Supported: openai.com, anthropic.com, or local endpoints (localhost/ollama)."
        )


def _call_openai(prompt: str) -> str:
    """Call OpenAI API."""
    model = MODEL_NAME or "gpt-4.1-mini"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You turn structured data summaries into engaging personal recaps."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
    }
    headers = {
        "Authorization": f"Bearer {MODEL_API_KEY}",
        "Content-Type": "application/json",
    }
    response = requests.post(MODEL_API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _call_anthropic(prompt: str) -> str:
    """Call Anthropic API."""
    model = MODEL_NAME or "claude-sonnet-4-20250514"
    payload = {
        "model": model,
        "max_tokens": 2048,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
    }
    headers = {
        "x-api-key": MODEL_API_KEY,
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    response = requests.post(MODEL_API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["content"][0]["text"]


def _call_ollama(prompt: str) -> str:
    """
    Call Ollama or other local OpenAI-compatible endpoint.

    Uses OpenAI-compatible chat completions format.
    API key is optional for local endpoints.
    Longer timeout (120s) to accommodate slower local models.
    """
    model = MODEL_NAME or "llama3.2"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You turn structured data summaries into engaging personal recaps."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}

    # Add auth header if API key is provided (some local setups require it)
    if MODEL_API_KEY:
        headers["Authorization"] = f"Bearer {MODEL_API_KEY}"

    response = requests.post(MODEL_API_URL, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
