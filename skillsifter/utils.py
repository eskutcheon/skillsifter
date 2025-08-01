import sys
from pathlib import Path
from typing import Dict, List
import yaml
from .config import TEMPLATE_FILE



def read_source(src: str | None) -> str:
    """ For now: `src` = path or "-" for stdin. Later plug in scraper API. """
    if src and src != "-":
        return Path(src).read_text()
    return sys.stdin.read()


def load_hierarchy() -> Dict:
    with TEMPLATE_FILE.open() as fh:
        return yaml.safe_load(fh)

def flatten_hierarchy(node, path=()) -> List[str]:
    if isinstance(node, list):
        return [" / ".join(path)]
    out = []
    for k, v in node.items():
        out.extend(flatten_hierarchy(v, path + (k,)))
    return out
