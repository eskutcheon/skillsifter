

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
# local imports
from skillsifter import config
from skillsifter.prompt import build_system, make_prompt
from skillsifter.utils import read_source
from skillsifter.llm import generate
from skillsifter.extractor import prune_conf, dedupe



# TODO: replace with custom types for add_argument `type=` parameter later
def validate_args(args):
    assert args.max_dupes > 0, "'max-dupes' must be greater than 0"
    assert 0 <= args.min_conf < 1, "'min-conf' must be in interval [0,1)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", help="Path to txt or - for stdin")
    parser.add_argument("-o", "--outdir", type=Path, default=config.OUT_DIR)
    # TODO: add options from config later
    parser.add_argument("--mode", choices=["local", "remote", "openai"], default=config.MODE,
                        help="specify run mode to use local or remote (with HF inference endpoint) model")
    parser.add_argument("--template", type=Path, default=config.TEMPLATE_FILE)
    parser.add_argument("--max-dupes", type=int, default=config.MAX_DUPES)
    parser.add_argument("--min-conf", type=float, default=config.MIN_CONF)
    parser.add_argument("--model", choices=config.MODEL_REGISTRY, default=config.MODEL_KEY)
    args = parser.parse_args()
    # get dictionary with model info
    model_info = config.resolve_model(args.model, args.mode)
    # build prompt
    system_msg = build_system(args.max_dupes, args.min_conf)
    source_txt = read_source(args.source)
    # call backend
    #result = generate(model_info, full_prompt)
    if args.mode == "openai":
        # pass system & user separately (OpenAI backend builds messages)
        result = generate(model_info, system_msg, source_txt)
    else:
        full_prompt = make_prompt(model_info["style"], system_msg, source_txt)
        result = generate(model_info, full_prompt)
    result = dedupe(prune_conf(result))
    # write file with response and metadata
    meta = result.get("metadata", {})
    slug = re.sub(r"[^A-Za-z0-9]+", "_", meta.get("role_title", "posting"))[:40]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.outdir.mkdir(exist_ok=True)
    outfile = args.outdir / f"{slug or 'posting'}_{ts}.json"
    outfile.write_text(json.dumps(result, indent=2))
    print(f"Saved to '{outfile}'")

if __name__ == "__main__":
    main()
