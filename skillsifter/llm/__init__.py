# skillsifter/llm/__init__.py
"""
Dispatch to the correct backend (local or remote) based on `model_info`.
`model_info` is the dict returned by `config.resolve_model()`, e.g.
    {"mode": "remote", "ident": "<endpoint-url>", "style": "chatml"}
Both back-ends receive exactly the same signature:
    generate(model_info: dict, prompt: str) -> dict
"""

from . import remote, local, openai

# TODO: should probably be moved to a __main__.py file

def generate(model_info: dict, *args) -> dict: # args should include the prompt str
    if model_info["mode"] == "local":
        return local.generate(model_info, *args)
    if model_info["mode"] == "remote":
        return remote.generate(model_info, *args)
    if model_info["mode"] == "openai":
        # args = (system_msg, user_msg)
        return openai.generate(model_info, *args)
    raise ValueError(f"Unsupported mode {model_info['mode']}")