import base64
import time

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


class MistralModel:
    def __init__(self, client, model="mistral-large-latest", max_retries=5, sleep_s=5):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self.sleep_s = sleep_s

    def _execute(self, messages):
        def _call():
            return self.client.chat.complete(
                model=self.model,
                messages=messages,
            )

        start = time.time()
        resp = call_with_retry(_call, self.max_retries, self.sleep_s)
        elapsed = time.time() - start

        usage = getattr(resp, "usage", None)
        if not usage:
            return resp.choices[0].message.content, elapsed, 0, 0, 0

        return (
            resp.choices[0].message.content,
            elapsed,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
        )

    def text(self, prompt: str):
        return self._execute([{"role": "user", "content": prompt}])

    def image(self, prompt: str, image_path: str):
        img = encode_image(image_path)
        return self._execute([{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
            ],
        }])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        img1 = encode_image(image1_path)
        img2 = encode_image(image2_path)

        return self._execute([{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img1}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img2}"}},
            ],
        }])