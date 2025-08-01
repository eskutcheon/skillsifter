import json
import re
from collections import defaultdict
from typing import Dict
from .config import MIN_CONF, MAX_DUPES



def first_json_block(text: str) -> str:
    stack, start = [], None
    for i, ch in enumerate(text):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}" and stack:
            stack.pop()
            if not stack and start is not None:
                return text[start : i + 1]
    raise ValueError("No JSON object found")


def _crop(raw: str, style: str) -> str:
    """ Return the substring that *should* start with '{'. """
    if style == "chatml":
        return raw.split("<|assistant|>", 1)[-1]
    if style == "mistral":
        return raw.split("### Response:", 1)[-1]
    if style == "llama":
        return raw.split("### Assistant:", 1)[-1]
    raise ValueError(f"Unknown style '{style}'")


def parse_assistant(raw: str, style: str) -> Dict:
    """ Extract first JSON object from the model output """
    assistant_out = _crop(raw, style).lstrip()
    json_obj = assistant_out if assistant_out.startswith("{") else first_json_block(assistant_out)
    obj = json.loads(json_obj)
    return obj

def prune_conf(result: Dict) -> Dict:
    conf, skills = result.get("confidence", {}), result.get("skills", {})
    for cat in list(skills.keys()):
        skills[cat] = [s for s in skills[cat] if conf.get(f"{s}@{cat}", 1) >= MIN_CONF]
        if not skills[cat]:
            del skills[cat]
    result["skills"] = skills
    return result

def dedupe(result: Dict) -> Dict:
    seen = defaultdict(int) # int defaults to 0 if argument isn't given
    for cat, lst in result["skills"].items():
        result["skills"][cat] = [s for s in lst if seen.get(s, 0) < MAX_DUPES]
        for s in result["skills"][cat]:
            seen[s] += 1
    return result
