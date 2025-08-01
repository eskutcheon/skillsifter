# skillsifter/llm/openai.py
import requests, json
from ..config import OPENAI_TOKEN
from ..extractor import parse_assistant


OAI_HEADERS = {
    "Authorization": f"Bearer {OPENAI_TOKEN}",
    "Content-Type": "application/json",
}

def generate(model_info: dict, system_msg: str, user_msg: str) -> dict:
    """ Call OpenAI's /chat/completions endpoint
        model_info["ident"] gives the model name (e.g. "gpt-3.5-turbo").
    """
    body = {
        "model": model_info["ident"],
        "temperature": 0.1,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg},
        ],
    }
    print(OAI_HEADERS)
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers=OAI_HEADERS,
        data=json.dumps(body),
        timeout=90,
    )
    r.raise_for_status()
    raw = r.json()["choices"][0]["message"]["content"]
    return parse_assistant(raw, "chatml")   # OpenAI uses ChatML delimiter (assistant response starts immediately with the JSON when instructed)
