"""
Ollama Client - Talks to locally running Ollama models
Ollama must be running: https://ollama.com
"""

import requests
import time
from typing import Optional

OLLAMA_BASE_URL = "http://localhost:11434"


def get_available_models() -> list[str]:
    """Fetch list of models installed in Ollama."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception as e:
        print(f"⚠️  Could not connect to Ollama: {e}")
        print("   Make sure Ollama is running → https://ollama.com")
        return []


def ask_model(model: str, prompt: str, system: Optional[str] = None, timeout: int = 60) -> dict:
    """
    Send a prompt to an Ollama model and return response + metadata.
    Returns: { "response": str, "time_ms": float, "error": str or None }
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,       # deterministic for evaluation
            "num_predict": 256,     # limit output tokens
        }
    }
    if system:
        payload["system"] = system

    start = time.time()
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout
        )
        resp.raise_for_status()
        elapsed = (time.time() - start) * 1000
        data = resp.json()
        return {
            "response": data.get("response", "").strip(),
            "time_ms": round(elapsed, 1),
            "error": None
        }
    except requests.exceptions.Timeout:
        return {"response": "", "time_ms": timeout * 1000, "error": "Timeout"}
    except Exception as e:
        return {"response": "", "time_ms": 0, "error": str(e)}