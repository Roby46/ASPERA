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


class GeminiThinkingModel:
    def __init__(self, client, model="gemini-2.5-flash", thinking_budget=16384, max_retries=50, sleep_s=5):
        self.client = client
        self.model = model
        self.thinking_budget = thinking_budget
        self.max_retries = max_retries
        self.sleep_s = sleep_s
        self.config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget, include_thoughts=True))
        self.last_thinking_text = ""
        self.last_thinking_tokens = 0

    def _execute(self, contents):

        def _call():
            return self.client.models.generate_content(model=self.model, contents=contents, config=self.config)

        start = time.time()
        resp = call_with_retry(_call, self.max_retries, self.sleep_s)
        elapsed = time.time() - start

        # Split the parts: thought summaries (part.thought is True) vs the final answer.
        answer, thinking = "", ""
        cands = getattr(resp, "candidates", None) or []
        parts = (cands[0].content.parts or []) if cands and cands[0].content else []
        for p in parts:
            if not getattr(p, "text", None): continue
            if getattr(p, "thought", False): thinking += p.text
            else: answer += p.text

        usage = getattr(resp, "usage_metadata", None)
        in_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        think_tok = (getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0
        out_tok = ((getattr(usage, "candidates_token_count", 0) or 0) if usage else 0) + think_tok
        total_tok = (getattr(usage, "total_token_count", 0) or 0) if usage else 0
        if not total_tok: total_tok = in_tok + out_tok

        self.last_thinking_text = thinking
        self.last_thinking_tokens = think_tok

        return answer, elapsed, in_tok, out_tok, total_tok

    def text(self, prompt: str):
        return self._execute(prompt)

    def image(self, prompt: str, image_path: str):
        return self._execute([prompt, _img(image_path)])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        return self._execute([prompt, _img(image1_path), _img(image2_path)])
