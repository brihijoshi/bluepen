"""Synchronous OpenAI-compatible chat completions."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Endpoint:
    def __init__(self, url, model, api_key=None, *, disable_thinking=False):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.disable_thinking = disable_thinking

    def __call__(self, messages, *, temperature=0.0, max_tokens=512):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, json.dumps(payload).encode(), headers)
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(
                f"{self.model} returned HTTP {exc.code}: "
                f"{exc.read(2048).decode(errors='replace')}"
            ) from exc
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{self.model} returned an empty message")
        return content.strip()
