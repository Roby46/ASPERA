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
    with open(path, "rb") as f: return base64.b64encode(f.read()).decode()


def _img(path: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encode_image(path)}"}}


def _split_content(content):
    """Split message.content into (answer, thinking). With reasoning on it is a list of chunks: type "thinking" (whose .thinking is a list of text chunks) and type "text". Duck-typed on purpose, so it works across mistralai SDK versions."""
    if isinstance(content, str): return content, ""
    answer, thinking = "", ""
    for chunk in content or []:
        ctype = getattr(chunk, "type", None)
        if ctype == "thinking":
            for inner in getattr(chunk, "thinking", None) or []: thinking += getattr(inner, "text", "") or ""
        elif ctype == "text": answer += getattr(chunk, "text", "") or ""
    return answer, thinking


class MistralThinkingModel:
    """Mistral (direct API) with reasoning. Same interface and return tuple as MistralModel: (text, elapsed, in_tok, out_tok, total_tok).
    The returned text is ONLY the final answer (thinking chunks are stripped), so the evaluation functions need no change.
    After every call, last_thinking_text and last_thinking_tokens hold the thinking info of that call.
    Mistral Large 4 accepts reasoning_effort in {"low", "medium", "high"}; Mistral Small 4 / Medium 3.5 accept {"high", "none"}."""

    def __init__(self, client, model="mistral-large-4-0", reasoning_effort="high", max_retries=5, sleep_s=5):
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.sleep_s = sleep_s
        self.last_thinking_text = ""
        self.last_thinking_tokens = 0

    def _execute(self, messages):

        def _call():
            return self.client.chat.complete(model=self.model, messages=messages, reasoning_effort=self.reasoning_effort)

        start = time.time()
        resp = call_with_retry(_call, self.max_retries, self.sleep_s)
        elapsed = time.time() - start

        answer, thinking = _split_content(resp.choices[0].message.content)

        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        total_tok = getattr(usage, "total_tokens", in_tok + out_tok) if usage else 0

        # Same estimate as ClaudeThinkingModel: billed output tokens - visible answer tokens (~4 chars per token).
        # Sanity check once: this should be close to len(last_thinking_text) / 4.
        self.last_thinking_text = thinking
        self.last_thinking_tokens = max(0, out_tok - len(answer) // 4)

        return answer, elapsed, in_tok, out_tok, total_tok

    def text(self, prompt: str):
        return self._execute([{"role": "user", "content": prompt}])

    def image(self, prompt: str, image_path: str):
        return self._execute([{"role": "user", "content": [{"type": "text", "text": prompt}, _img(image_path)]}])

    def images(self, prompt: str, image1_path: str, image2_path: str):
        return self._execute([{"role": "user", "content": [{"type": "text", "text": prompt}, _img(image1_path), _img(image2_path)]}])