# skillsifter/llm/local.py
"""
Local backend — runs *any* HF model through `transformers.pipeline`
- One pipeline is cached per repo-id (so repeated calls are instant)
- The caller passes an already-formatted `prompt` string
- We feed the prompt to the text-generation pipeline and hand the raw text to `parse_assistant()` to carve out the JSON.
"""

from functools import lru_cache
import torch
#from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from ..extractor import parse_assistant


"""
try one of the following `task` options for loading a model pipeline with transformers.pipeline():
"summarization",
"question-answering",
"text-classification",
"text-generation",
"text2text-generation",
"token-classification",
"document-question-answering"
"""

# TODO: long term, I may want some Preprocessor and Postprocessor classes with an abstract factory to build pipelines with the specific style, type, or model source


@lru_cache(maxsize=None)
def _load_pipe(repo_id: str):
    """ Build and cache a generation pipeline.
        `torch_dtype=torch.float16` works on most GPUs; fall back to CPU transparently if CUDA is absent.
    """
    print(f"Loading local model: '{repo_id}'...")
    print(f"NOTE FOR FIRST TIME SETUP: some models are very large and will take some time to download. \
        \nThe download will appear very slow at first because of the sharding method used, but should speed up after a few minutes.")
    return pipeline(
        task = "text-generation", # most general task for LLMs - consider the others in the comments above this function later
        model = repo_id,
        torch_dtype = torch.float16 if torch.cuda.is_available() else None,
        device_map = "auto",
        trust_remote_code = True,             # needed for many chat models
    )
    # tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
    # model = AutoModelForCausalLM.from_pretrained(
    #     repo_id,
    #     torch_dtype=torch.float16,
    #     device_map="auto",
    #     load_in_4bit=True,
    #     trust_remote_code=True,
    # )
    # return tok, model, model.device


def generate(model_info: dict, prompt: str) -> dict:
    """ Run inference locally (GPU or CPU).  The caller formats `prompt` according to `model_info["style"]` """
    pipe = _load_pipe(model_info["ident"])
    outputs = pipe(
        prompt,
        max_new_tokens=256,
        #temperature=0.1,
        repetition_penalty=1.1,
        do_sample=False, # deterministic; flip if desired
        return_full_text=True,
    )
    print("length of outputs: ", len(outputs))
    print("other keys of outputs[0]: ", list(outputs[0].keys()))
    raw = outputs[0]["generated_text"]
    # tok, model, device = _load(model_info["ident"])
    # input_kwargs = tok(prompt, return_tensors="pt").to(device)
    # with torch.inference_mode():
    #     ids = model.generate(
    #         **input_kwargs,
    #         max_new_tokens=1024,
    #         temperature=0.1,
    #         repetition_penalty=1.1,
    #         eos_token_id=tok.eos_token_id,
    #     )
    # raw = tok.decode(ids[0], skip_special_tokens=False)
    print("raw text:\n", raw.split("### Assistant:")[-1])
    return parse_assistant(raw, model_info["style"])
