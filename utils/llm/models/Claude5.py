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
    with open(path, "rb") as f: return base64.b64encode(f.read()).decode()


def _img(path: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": MIME_TYPE, "data": encode_image(path)}}


class Claude5Model:
    """Claude Haiku 5.5 on Vertex (needs the global endpoint client) with thinking turned off.
    Same interface and return tuple as ClaudeModel: (text, elapsed, in_tok, out_tok, total_tok)."""

    def __init__(self, client, model="claude-haiku-5-5", max_tokens=30000, max_retries=50, sleep_s=5):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.sleep_s = sleep_s

    def _execute(self, messages):

        def _call():
            return self.client.messages.create(model=self.model, max_tokens=self.max_tokens, thinking={"type": "disabled"}, messages=messages, stream=True)

        start = time.time()
        stream = call_with_retry(_call, self.max_retries, self.sleep_s)

        text = ""
        in_tok = 0
        out_tok = 0

        for event in stream:
            if event.type == "message_start":
                usage = getattr(event.message, "usage", None)
                if usage: in_tok = getattr(usage, "input_tokens", 0)

            elif event.type == "content_block_delta":
                delta = getattr(event, "delta", None)
                if delta and hasattr(delta, "text"): text += delta.text

            elif event.type == "message_delta":
                usage = getattr(event, "usage", None)
                if usage: out_tok = getattr(usage, "output_tokens", 0)

        elapsed = time.time() - start

        return text, elapsed, in_tok, out_tok, in_tok + out_tok

    def text(self, prompt: str):
        return self._execute([{"role": "user", "content": prompt}])

    def image(self, prompt: str, image_path: str):
        return self._execute([{"role": "user", "content": [{"type": "text", "text": prompt}, _img(image_path)]}])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        return self._execute([{"role": "user", "content": [{"type": "text", "text": prompt}, _img(image1_path), _img(image2_path)]}])