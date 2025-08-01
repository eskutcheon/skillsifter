import textwrap
# from .config import MAX_DUPES, MIN_CONF
from .utils import flatten_hierarchy, load_hierarchy

# CHAT_START = "<|system|>\n{sys}\n<|end|>\n<|user|>\n{usr}\n<|end|>\n<|assistant|>"

def build_system(max_dupes: int, min_conf: float) -> str:
    leaf_paths = flatten_hierarchy(load_hierarchy())
    bullets = "\n".join(f"- {p}" for p in leaf_paths)
    prompt = f"""You are an expert AI job-posting parser with the following extraction tasks:
    **Task 1 - Skills**
    - For every technical skill entity you find, output:
        {{ "category": <string>, "name": <string>, "confidence": <0-1> }}
    - A named skill may appear in up to {max_dupes} categories; drop extra mappings below {min_conf} confidence.


    **Task 2 - Metadata**
    - Extract company, role_title, salary_text, experience_level, company_industry, date_posted (yyyy-mm-dd).
    - Leave the field empty if not found.

    Return only valid JSON matching the schema.
    """
    return textwrap.dedent(prompt)

# def wrap_chat(system_msg: str, user_msg: str) -> str:
#     return CHAT_START.format(sys=system_msg.strip(), usr=user_msg.strip())


def _format_chatml(system_msg: str, user_msg: str) -> str:
    return (
        "<|system|>\n"   + system_msg.strip() + "\n<|end|>\n" +
        "<|user|>\n"     + user_msg.strip()   + "\n<|end|>\n" +
        "<|assistant|>"
    )

def _format_mistral(system_msg: str, user_msg: str) -> str:
    return system_msg + "\n\n" + user_msg + "\n\n### Response:\n"

def _format_llama(system_msg: str, user_msg: str) -> str:
    return (
        f"<<SYS>>\n{system_msg.strip()}\n<</SYS>>\n\n" +
        f"### User:\n{user_msg.strip()}\n\n" +
        "### Assistant:\n" +
        "**Respond with valid JSON ONLY. No other text.**\n"
    )


# TODO: eventually create helper functions for each style
def make_prompt(style: str, system_msg: str, user_msg: str) -> str:
    """ Return one string ready for the model identified by `style` with the given messages """
    if style == "chatml":     # Zephyr / Mistral-chat derivative
        return _format_chatml(system_msg, user_msg)
    if style == "mistral":    # older instruct style-> just concatenate
        return _format_mistral(system_msg, user_msg)
    if style == "llama": # TinyLlama / Llama-2 chat
        return _format_llama(system_msg, user_msg)
    raise ValueError(f"Unknown prompt style '{style}'")