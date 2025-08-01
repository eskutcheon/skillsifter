# skillsifter/llm/remote.py
import requests
from ..config import HF_TOKEN
# from ..prompt import make_prompt
from ..extractor import parse_assistant


HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}" if HF_TOKEN else "",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


def generate(model_info: dict, prompt: str) -> dict:
    """ Send the prompt to Hugging Face's serverless Inference API or any custom Inference Endpoint.
        model_info["ident"] -> full URL of the endpoint
    """
    body = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 1024,
            "temperature": 0.1,
            "repetition_penalty": 1.1,
        },
    }
    r = requests.post(model_info["ident"], headers=HEADERS, json=body, timeout=90)
    r.raise_for_status()
    raw = r.json()[0]["generated_text"]
    return parse_assistant(raw)
