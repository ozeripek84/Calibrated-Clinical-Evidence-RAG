"""Settings, read once from the environment (and an optional, git-ignored .env file)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = Path(os.getenv("CCE_DATA") or ROOT / "data")
MODELS = ROOT / "models"

# "ollama" (default, a small local model), "openai" (any OpenAI-compatible endpoint) or "anthropic"
# (default when ANTHROPIC_API_KEY is set).
LLM_PROVIDER = os.getenv("LLM_PROVIDER") or (
    "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "ollama"
)
LLM_MODEL = os.getenv("LLM_MODEL") or (
    "claude-opus-5-6" if LLM_PROVIDER == "anthropic" else "qwen3.5:4b"
)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or "http://localhost:11434/v1"
# For OpenAI-compatible models that think: "none", "low", ... Measured with "none": a local model
# that thinks first has no room left for its answer.
LLM_EFFORT = os.getenv("LLM_EFFORT") or ("none" if LLM_PROVIDER == "ollama" else None)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "ollama"
