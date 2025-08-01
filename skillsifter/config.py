import os
import sys
from pathlib import Path
import dotenv


# load tokens.env just once
dotenv.load_dotenv(os.path.abspath("tokens.env"), override=False)
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")        # used by remote backend
OPENAI_TOKEN = os.getenv("OPENAI_API_KEY", "")       # future-proofing
# defaults for *non-secret* parameters (CLI can override)
TEMPLATE_FILE = Path("skills_template.yaml")
OUT_DIR       = Path("results")
MAX_DUPES     = 3
MIN_CONF      = 0.2
MODE          = "remote"   # "remote" | "local | openai"
MODEL_KEY     = "zephyr-7b-beta"

# model registry for supported NLP models - keys become CLI options
MODEL_REGISTRY = {
    # key, mode, repo name or API endpoint, chat_style
    "zephyr-7b-beta": {
        "remote": ("https://huggingface.co/HuggingFaceH4/zephyr-7b-beta", "chatml"), #"https://api-inference.huggingface.co/models/huggingfaceh4/zephyr-7b-beta", "chatml"),
        "local":  ("huggingfaceh4/zephyr-7b-beta", "chatml")
    },
    "tinyllama-1.1b": {
        "remote": ("https://api-inference.huggingface.co/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama"),
        "local":  ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama")
    },
    "mistral-7b": {
        "local":  ("mistralai/Mistral-7B-Instruct-v0.2", "mistral")
    },
# ---------- OpenAI chat models (remote-only) --------------------
    # key              mode      model-name-in-API      prompt style
    "gpt-3.5-turbo": {
        "openai": ("gpt-3.5-turbo", "openai") # TODO: change to "chatml" later
    },
    "gpt-4o": {
        "openai": ("gpt-4o-mini", "openai")
    },
}


def resolve_model(key: str, mode: str = MODE) -> dict:
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key '{key}'. Choose from {list(MODEL_REGISTRY.keys())}.")
    if mode not in MODEL_REGISTRY[key]:
        raise KeyError(f"Specified mode '{mode}' for model '{key}' not supported. Choose from {list(MODEL_REGISTRY[key].keys())}.")
    identifier, style = MODEL_REGISTRY[key][mode]
    return {"mode": mode, "ident": identifier, "style": style}
