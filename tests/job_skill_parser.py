# tests/job_skill_parser.py
# -*- coding: utf-8 -*-
"""
    Extended LLM-powered skill & metadata extractor.
    ------------------------------------------------
    Requires: requests, pyyaml, python-dateutil
"""

#? NOTE: this was an early-stage exploration of the problem, now replaced by the Python project structure.

import json
import os
import sys
import textwrap
#from unicodedata import normalize
#import re
import requests
import yaml   # pip install pyyaml
from pathlib import Path
from datetime import datetime, timezone
#from pprint import pprint
from typing import Dict, List, Tuple


# ------------------------------------------------------------------ #
# Configuration - tweak these two items to point at a different model
# ------------------------------------------------------------------ #

TEMPLATE_FILE = Path(os.getenv("SKILL_TEMPLATE", "skills_template.yaml"))
MODEL_ENDPOINT = os.getenv(
    "MODEL_ENDPOINT",
    "https://api-inference.huggingface.co/models/huggingfaceh4/zephyr-7b-beta"
    #"https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2",
)
HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
API_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}" if HF_TOKEN else "",
    "Accept": "application/json",
    "Content-Type": "application/json",
}
MAX_DUPES = int(os.getenv("MAX_DUPES", 3))      # per skill
MIN_CONF = float(os.getenv("MIN_CONF", 0.2))    # minimum confidence


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


# ---------------- NEW -----------------------------------------------
# Zephyr / Mistral‑style chat prompt template
def make_chatml(system_msg: str, user_msg: str) -> str:
    """
    Return a single string in the format Zephyr expects:
    <|system|>
    {system text}
    <|end|>
    <|user|>
    {user text}
    <|end|>
    <|assistant|>
    """
    return (
        "<|system|>\n" + system_msg.strip() + "\n<|end|>\n"
        "<|user|>\n"   + user_msg.strip() + "\n<|end|>\n"
        "<|assistant|>"
    )

# Extract the first {...} JSON block from messy text ------------------
def first_json_block(text: str) -> str:
    """ Scan the string and return the first balanced JSON object, or raise ValueError if none is found. """
    stack = []
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if not stack:
                start = i
            stack.append("{")
        elif ch == "}":
            if stack:
                stack.pop()
                if not stack and start is not None:
                    return text[start : i + 1]
    raise ValueError("No JSON object found in model output")
# --------------------------------------------------------------------


def load_hierarchy() -> Dict:
    with TEMPLATE_FILE.open() as fh:
        return yaml.safe_load(fh)

def flatten_hierarchy(node, path=()) -> List[str]:
    """Return a flat list of full category paths (leaf nodes only)."""
    if isinstance(node, list):                       # reached leaf skill list
        return [" / ".join(path)]
    out = []
    for k, v in node.items():
        out.extend(flatten_hierarchy(v, path + (k,)))
    return out

def build_sys_prompt(hierarchy: Dict) -> str:
    leaf_paths = flatten_hierarchy(hierarchy)
    leaf_bullets = "\n".join(f"- {p}" for p in leaf_paths)
    return textwrap.dedent(f"""\
        You are an expert AI job-posting parser.
        **Task 1 - Skills**
        • Examine the user's text and map every distinct technology, framework, library, math/stat topic, engineering tool, etc. to exactly *one* category below *unless* a skill is clearly multi-disciplinary; in that rare case, you may list it under ≤ {MAX_DUPES} categories.
        • Return a JSON object of *arrays*. Keys are the category paths shown next; values are sorted lists of strings.
        • Also output a second object giving a confidence score 0-1 per mapping. Discard any mapping with confidence < {MIN_CONF}.

        Category paths:
        {leaf_bullets}

        **Task 2 - Metadata**
        Extract where possible:
            company, role_title, salary_text, experience_level, company_industry, date_posted (ISO 8601 yyyy-mm-dd)
        Put these in a separate top-level key called "metadata".

        Respond with _only_ valid JSON shaped like:
        {{
          "skills": {{ "<cat path>": [...] }},
          "confidence": {{ "<skill>@<cat path>": 0.<n> }},
          "metadata": {{
              "company": "...",
              "role_title": "...",
              "salary_text": "...",
              "experience_level": "...",
              "company_industry": "...",
              "date_posted": "yyyy-mm-dd"
          }}
        }}
        """)  # noqa: E501
        # • Do NOT repeat the instructions or the job text.
        # • Your entire answer MUST be valid JSON and nothing else.


def call_llm(system_prompt: str, user_block: str) -> Dict:
    """ Send a single ChatML‑formatted string to Zephyr and return parsed JSON. """
    chat_prompt = make_chatml(system_prompt, user_block)
    payload = {
        "inputs": chat_prompt, #f"{system_prompt}\n\n{user_block}",
        "parameters": {"max_new_tokens": 1024, "temperature": 0.15, "repetition_penalty": 1.1} #, "top_p": 0.95, "top_k": 50, "do_sample": True, "return_full_text": False, "stop": ["},
    }
    resp = requests.post(
        MODEL_ENDPOINT,
        headers=API_HEADERS,
        json=payload, #using `json` for automatic header & utf‑8 configuration
        timeout=90) #data=json.dumps(body), timeout=90)
    resp.raise_for_status()
    raw = resp.json()[0]["generated_text"]
    assistant_out = raw.split("<|assistant|>", 1)[-1].lstrip()
    # pprint(normalize('NFKD', raw).encode('ascii', 'ignore').decode("ascii", errors="ignore"), indent=2)
    try: # if the model behaved properly, raw *starts* with '{'
        #return json.loads(raw if raw.lstrip().startswith("{") else first_json_block(raw))
        if assistant_out.startswith("{"):
            return json.loads(assistant_out)
        return json.loads(first_json_block(assistant_out))
    except json.JSONDecodeError as e: # otherwise carve out the JSON.
        raise RuntimeError(f"Model returned non-JSON response:\n{assistant_out[:400]}...") from e

def prune_low_conf(result: Dict) -> Dict:
    conf = result.get("confidence", {})
    skillmap = result.get("skills", {})
    for cat, skills in list(skillmap.items()):
        skillmap[cat] = [s for s in skills if conf.get(f"{s}@{cat}", 1.0) >= MIN_CONF]
        if not skillmap[cat]:
            del skillmap[cat]
    result["skills"] = skillmap
    return result

def save_json(payload: Dict, dest: Path) -> None:
    dest.write_text(json.dumps(payload, indent=2))
    print(f"Saved JSON to {dest}")



# --------------------------------------------------------------------------- #
# Main CLI                                                                    #
# --------------------------------------------------------------------------- #
def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("infile", nargs="?", help="Path or - for STDIN")
    parser.add_argument("-o", "--outdir", default="results", help="folder to write JSON")
    parser.add_argument("--keep-dupes", action="store_true", help="allow the same skill in ≤ MAX_DUPES categories")
    args = parser.parse_args()
    text = Path(args.infile).read_text() if args.infile and args.infile != "-" else sys.stdin.read()
    hierarchy = load_hierarchy()
    prompt = build_sys_prompt(hierarchy)
    parsed = prune_low_conf(call_llm(prompt, text))
    if not args.keep_dupes:
        seen = {}
        for cat, skills in parsed["skills"].items():
            parsed["skills"][cat] = [s for s in skills if seen.setdefault(s, 0) < MAX_DUPES]
            for s in parsed["skills"][cat]:
                seen[s] += 1
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    fname = "test_file_output"
    #fname = re.sub(r"[^A-Za-z0-9]+", "_", parsed["metadata"].get("role_title", "posting"))[:40]
    timestamp = datetime.now(tz = timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    save_json(parsed, outdir / f"{fname}_{timestamp}.json")

if __name__ == "__main__":
    main()



# TODO: long term might want to keep a list of fortune 500 companies and industries to match against and rate skills in accompanying posts higher than others