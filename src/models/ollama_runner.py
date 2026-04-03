"""
Ollama LLM Runner — interfaces with local Ollama server (http://localhost:11434).
Falls back to simulated attribution when Ollama is not available.
"""
from __future__ import annotations
import numpy as np
import json
from typing import Optional


RECOMMENDED_MODELS = ["phi3:mini", "llama3.1:8b", "mistral:7b"]


class OllamaRunner:
    def __init__(self, model_name: str = "phi3:mini", base_url: str = "http://localhost:11434"):
        self.model = model_name
        self.base_url = base_url

    def is_available(self) -> bool:
        try:
            import requests
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def list_local_models(self) -> list:
        try:
            import requests
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        try:
            import requests
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }
            r = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=180)
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            return f"[ERROR: {e}]"

    def get_attribution(self, prompt: str, response: str, window_size: int = 5) -> np.ndarray:
        """
        Black-box occlusion attribution.
        Masks windows of words and measures response similarity drop.
        Returns word-level attribution array [0,1].
        """
        words = prompt.split()
        N = len(words)
        if N == 0:
            return np.array([])

        baseline_words = set(response.lower().split())
        attributions = np.zeros(N)

        for start in range(0, N, window_size):
            end = min(start + window_size, N)
            masked = words[:start] + ["[CONTEXT_REMOVED]"] + words[end:]
            masked_prompt = " ".join(masked)
            masked_resp = self.generate(masked_prompt, max_tokens=len(response.split()) + 10)

            masked_words = set(masked_resp.lower().split())
            if baseline_words:
                overlap = len(baseline_words & masked_words) / len(baseline_words)
            else:
                overlap = 1.0
            importance = max(0.0, 1.0 - overlap)
            for i in range(start, end):
                attributions[i] = importance

        if attributions.max() > 1e-8:
            attributions /= attributions.max()
        return attributions


class MockRunner:
    """
    Fallback runner for testing without Ollama.
    Returns plausible-looking responses and random attributions.
    """
    def __init__(self, model_name: str = "mock"):
        self.model = model_name

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> str:
        # Extract a plausible answer from the prompt
        lines = [l.strip() for l in prompt.split("\n") if l.strip()]
        for line in reversed(lines):
            if "answer" in line.lower() and len(line) > 10:
                words = line.split()
                if len(words) > 3:
                    return " ".join(words[-3:])
        return "I don't know."

    def get_attribution(self, prompt: str, response: str, **kwargs) -> np.ndarray:
        words = prompt.split()
        N = len(words)
        if N == 0:
            return np.array([])
        attr = np.abs(np.random.randn(N))
        attr /= attr.max() + 1e-8
        return attr


def get_runner(model_name: str = "phi3:mini") -> OllamaRunner | MockRunner:
    """Returns an OllamaRunner if Ollama is available, else MockRunner."""
    runner = OllamaRunner(model_name)
    if runner.is_available():
        print(f"Ollama available. Models: {runner.list_local_models()}")
        return runner
    print("Ollama not available — using MockRunner for testing.")
    return MockRunner(model_name)
