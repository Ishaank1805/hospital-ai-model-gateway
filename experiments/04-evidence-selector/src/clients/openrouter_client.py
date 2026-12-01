"""
OpenRouter Client for Zero-Cost Model Routing.
Supports openrouter/free auto-routing and specific :free endpoints.
"""

import os
import time
import requests
from typing import Dict, Any, Optional, List

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None, default_model: str = "openrouter/free"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            # Check for .env file if not present in environment
            env_file = os.path.join(os.getcwd(), ".env")
            if os.path.exists(env_file):
                with open(env_file, "r") as f:
                    for line in f:
                        if line.startswith("OPENROUTER_API_KEY="):
                            self.api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                            break
        self.default_model = default_model

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = "You are a clinical assistant.",
        model: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.2,
        retries: int = 3
    ) -> Dict[str, Any]:
        """
        Sends a completion request to OpenRouter.
        Defaults to 'openrouter/free' at $0 cost.
        """
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not configured.")

        selected_model = model or self.default_model
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Ishaank1805/hospital-ai-model-gateway",
            "X-Title": "Hospital AI Model Gateway"
        }

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": selected_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature
        }

        for attempt in range(retries):
            t0 = time.time()
            try:
                response = requests.post(
                    OPENROUTER_URL,
                    headers=headers,
                    json=payload,
                    timeout=45
                )
                dur = time.time() - t0
                
                if response.status_code == 200:
                    data = response.json()
                    choice = data["choices"][0]["message"]
                    content = (choice.get("content") or choice.get("reasoning") or "").strip()
                    usage = data.get("usage", {})
                    routed_model = data.get("model", selected_model)
                    cost = usage.get("cost", 0.0)

                    return {
                        "text": content,
                        "model": routed_model,
                        "latency_ms": round(dur * 1000.0, 2),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "cost": cost,
                        "status": "success"
                    }
                elif response.status_code in (429, 502, 503):
                    time.sleep(2 ** attempt + 1)
                else:
                    return {
                        "text": "",
                        "model": selected_model,
                        "latency_ms": round(dur * 1000.0, 2),
                        "error": f"HTTP {response.status_code}: {response.text}",
                        "status": "error"
                    }
            except Exception as e:
                if attempt == retries - 1:
                    return {
                        "text": "",
                        "model": selected_model,
                        "latency_ms": round((time.time() - t0) * 1000.0, 2),
                        "error": str(e),
                        "status": "error"
                    }
                time.sleep(2 ** attempt + 1)

        return {"text": "", "status": "failed", "error": "Max retries exceeded"}
