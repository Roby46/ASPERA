from .Mistral import MistralModel
from .MistralThinking import MistralThinkingModel
from .Mistral4 import Mistral4Model
from .Claude import ClaudeModel
from .Claude5 import Claude5Model
from .ClaudeThinking import ClaudeThinkingModel
from .Gemini import GeminiModel
from .GeminiThinking import GeminiThinkingModel
from .Gemini3 import Gemini3Model
from .Grok import GrokModel
from .Llama import LlamaModel
from utils.llm import vertex

# name -> (model class, client factory, constructor arguments)
MODELS = {
    "mistral": (MistralModel, vertex.get_mistral_client, dict(max_retries=10, sleep_s=10)),
    "mistral_thinking": (MistralThinkingModel, vertex.get_mistral_client, dict(max_retries=30, sleep_s=15)),
    "mistral4": (Mistral4Model, vertex.get_mistral_client, dict(max_retries=30, sleep_s=15)),
    "claude": (ClaudeModel, vertex.get_claude_client, dict(max_retries=10, sleep_s=10)),
    "claude5": (Claude5Model, vertex.get_claude_client, dict(max_retries=10, sleep_s=10)),
    "claude_thinking": (ClaudeThinkingModel, vertex.get_claude_client, dict(max_retries=30, sleep_s=15)),
    "gemini": (GeminiModel, vertex.get_gemini_client, dict(max_retries=10, sleep_s=10)),
    "gemini_thinking": (GeminiThinkingModel, vertex.get_gemini_client, dict(max_retries=10, sleep_s=10)),
    "gemini3": (Gemini3Model, vertex.get_gemini_global_client, dict(model="gemini-3.8-flash", max_retries=10, sleep_s=10)),
    "grok": (GrokModel, vertex.get_grok_client, dict(max_retries=10, sleep_s=10)),
    "llama": (LlamaModel, vertex.get_llama_client, dict(max_retries=10, sleep_s=10)),
}

def build_model(name):
    cls, get_client, kwargs = MODELS[name]
    return cls(get_client(), **kwargs)