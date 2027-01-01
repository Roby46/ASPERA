import base64
import time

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
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


class GeminiModel:
    def __init__(self, client, model="gemini-2.5-flash", max_retries=50, sleep_s=5):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self.sleep_s = sleep_s

    def _execute(self, contents):
        def _call():
            return self.client.models.generate_content(
                model=self.model,
                contents=contents,
            )

        start = time.time()
        resp = call_with_retry(_call, self.max_retries, self.sleep_s)
        elapsed = time.time() - start

        usage = getattr(resp, "usage_metadata", None)
        if not usage:
            return resp.text, elapsed, 0, 0, 0

        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = getattr(usage, "candidates_token_count", 0) or 0
        total_tok = getattr(usage, "total_token_count", 0) or (in_tok + out_tok)

        return resp.text, elapsed, in_tok, out_tok, total_tok

    def text(self, prompt: str):
        return self._execute(prompt)

    def image(self, prompt: str, image_path: str):
        return self._execute([
            prompt,
            {"inline_data": {"mime_type": MIME_TYPE, "data": encode_image(image_path)}},
        ])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        return self._execute([
            prompt,
            {"inline_data": {"mime_type": MIME_TYPE, "data": encode_image(image1_path)}},
            {"inline_data": {"mime_type": MIME_TYPE, "data": encode_image(image2_path)}},
        ])