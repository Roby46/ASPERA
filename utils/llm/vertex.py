import os
from pathlib import Path

import google.auth
import google.auth.transport.requests
from anthropic import AnthropicVertex
from dotenv import load_dotenv
from google import genai
from openai import OpenAI
#from mistralai import Mistral
from mistralai.client import Mistral
load_dotenv("keys.env")

PROJECT = "cyberte"
_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


def _credentials():
    sa_path = os.getenv("GCP_SERVICE_ACCOUNT_PATH")
    if sa_path:
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_file(sa_path, scopes=_SCOPES)
    creds, _ = google.auth.default(scopes=_SCOPES)
    return creds


def get_gemini_client() -> genai.Client:
    """google-genai client (Gemini on Vertex)."""
    return genai.Client(
        vertexai=True, project=PROJECT, location="us-central1", credentials=_credentials()
    )

def get_mistral_client ():
     return Mistral(os.getenv("MISTRAL_API_KEY"))

def get_claude_client() -> AnthropicVertex:
    """AnthropicVertex client (Claude on Vertex)."""
    return AnthropicVertex(project_id=PROJECT, region="us-east5", credentials=_credentials())

def get_gemini_global_client() -> genai.Client:
    """google-genai client on the global endpoint (needed by Gemini 3.x)."""
    return genai.Client(vertexai=True, project=PROJECT, location="global", credentials=_credentials())

def get_claude_global_client() -> AnthropicVertex:
    """AnthropicVertex client on the global endpoint (required by Claude 5.x models)."""
    return AnthropicVertex(project_id=PROJECT, region="global", credentials=_credentials())

def get_grok_client() -> OpenAI:
    """Grok on Vertex MaaS (global endpoint)."""
    return _maas_client(
        f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi"
    )


def get_llama_client() -> OpenAI:
    """Llama 4 on Vertex MaaS (us-east5)."""
    return _maas_client(
        f"https://us-east5-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-east5/endpoints/openapi"
    )

def _maas_client(base_url: str) -> OpenAI:
    """OpenAI client for a Vertex MaaS OpenAI-compatible endpoint.

    The api_key is a short-lived access token minted from the credentials above;
    call the getter again to refresh it if a long session 401s.
    """
    creds = _credentials()
    creds.refresh(google.auth.transport.requests.Request())
    return OpenAI(base_url=base_url, api_key=creds.token)


def get_gpt_oss_client() -> OpenAI:
    """gpt-oss-120b (served in us-central1)."""
    return _maas_client(
        f"https://us-central1-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/endpoints/openapi"
    )


def get_qwen_client() -> OpenAI:
    """qwen3-next-80b (served on the global endpoint)."""
    return _maas_client(
        f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi"
    )