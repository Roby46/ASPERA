import base64
import time
from google.genai import types

MIME_TYPE = "image/png"

def call_with_retry(fn, max_retries=5, sleep=5):
    last_error = None

    for i in range(max_retries):
        try:
            return fn()
        except Exception as e:
            print(f"[retry {i+1}/{max_retries}] error:", e)
            last_error = e
            time.sleep(sleep)

    raise last_error

def encode_image(path: str) -> str:
    with open(path, "rb") as f: return base64.b64encode(f.read()).decode()


def _img(path: str) -> dict:
    return {"inline_data": {"mime_type": MIME_TYPE, "data": encode_image(path)}}


class Gemini3Model:
    """Gemini 3.x Flash on Vertex (needs the global endpoint client) with the lowest thinking level.
    Same interface and return tuple as GeminiModel: (text, elapsed, in_tok, out_tok, total_tok).
    thinking_level: "minimal" is supported by 3.5 Flash; 3.7 and 3.8 Flash do not accept it (lowest is "low").
    If None, it is picked from the model name. thinking_budget must NOT be used on Gemini 3.x.
    out_tok = answer tokens + thinking tokens (thinking is billed as output), so in_tok + out_tok == total_tok."""

    def __init__(self, client, model="gemini-3.5-flash", thinking_level=None, max_retries=50, sleep_s=5):
        self.client = client
        self.model = model
        self.thinking_level = thinking_level or ("low" if ("3.7" in model or "3.8" in model) else "minimal")
        self.max_retries = max_retries
        self.sleep_s = sleep_s
        self.config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level.upper()))
        self.last_thinking_tokens = 0

    def _execute(self, contents):

        def _call():
            return self.client.models.generate_content(model=self.model, contents=contents, config=self.config)

        start = time.time()
        resp = call_with_retry(_call, self.max_retries, self.sleep_s)
        elapsed = time.time() - start

        usage = getattr(resp, "usage_metadata", None)
        in_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        think_tok = (getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0
        out_tok = ((getattr(usage, "candidates_token_count", 0) or 0) if usage else 0) + think_tok
        total_tok = (getattr(usage, "total_token_count", 0) or 0) if usage else 0
        if not total_tok: total_tok = in_tok + out_tok

        self.last_thinking_tokens = think_tok

        return resp.text or "", elapsed, in_tok, out_tok, total_tok

    def text(self, prompt: str):
        return self._execute(prompt)

    def image(self, prompt: str, image_path: str):
        return self._execute([prompt, _img(image_path)])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        return self._execute([prompt, _img(image1_path), _img(image2_path)])