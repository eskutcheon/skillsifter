# skillsifter

> !!! A work in progress !!!

## Features
- **Skill Extraction:** Identify and extract technical skills, frameworks, libraries, mathematical/statistical disciplines, and engineering tools from job descriptions.
- **Categorization:** Map each skill to a predefined category hierarchy (e.g., Programming / Languages, Cloud & DevOps, Machine Learning / Computer Vision).
- **Confidence & Deduplication:** Prune low-confidence mappings and limit duplicate entries per skill to improve precision.
- **Metadata Extraction:** Pull out company name, role title, salary text, experience level, industry, and posting date.
- **Flexible Backends:** Switch between local transformer models, remote Hugging Face inference endpoints, or the OpenAI API via a unified interface.
- **Extensible Templates:** Define or update category hierarchies through a YAML template file (e.g., `skills_template.yaml`).
- **Batch Processing:** Read from text files or stdin, output structured JSON to a results directory with timestamped filenames.


## Installation
1. **Clone the repository:**
```bash
    git clone https://github.com/your-org/skillsifter.git
    cd skillsifter
```
2. **Create and activate a virtual environment:**
 ```bash
    python -m venv venv
    source venv/bin/activate  # macOS/Linux
    venv\Scripts\activate    # Windows
 ```
1. **Install dependencies:**
```bash
    # EITHER install CPU-only pytorch
    pip install torch
    # OR install PyTorch with your version of CUDA, replacing the "cu118" with "cu{your version}"
    pip install torch --index-url https://download.pytorch.org/whl/cu118
    # install all remaining requirements
    pip install -r requirements.txt
```
1. **Configure environment variables:**
    - Copy `tokens.env.example` to `tokens.env` and set `HUGGINGFACE_TOKEN` and/or `OPENAI_API_KEY`.

## Usage
```bash
# Parse a single job description file:
python cli.py path/to/job_posting.txt \
    --mode remote            # or 'local' or 'openai'
    --model zephyr-7b-beta   # choose from registry
    --min-conf 0.2           # confidence threshold
    --max-dupes 3            # duplicate limit per skill
# Results will be saved under the `results/` directory in JSON format.
```



## Directory Structure
```bash
skillsifter/
├── README.md
├── skills_template.yaml
├── requirements.txt
├── skillsifter            # package
│   ├── __init__.py
│   ├── config.py       # env / CLI flags in one place
│   ├── hierarchy.py    # loads & flattens the YAML template
│   ├── prompt.py       # builds the system prompt & ChatML wrapper
│   ├── extractor.py    # JSON slicing, confidence pruning, helpers
│   └── llm             # sub‑package with interchangeable back‑ends
│       ├── __init__.py
│       ├── remote.py   # Hugging Face Serverless / Inference Endpoint
│       └── local.py    # transformers‑based (GPU or CPU)
├── cli.py              # Entry-point CLI
└── tests/              # Unit tests for each module
```


## Current Prompt Structure (subject to change)

```python
f"""You are an expert AI job-posting parser with the following extraction tasks:
    **Task 1 - Skills**
    - Map every skill to exactly one category (<= {max_dupes} duplicates).
    - Drop extra mappings with confidence < {min_conf}.

    Category paths:
    {bullets}

    **Task 2 - Metadata**
    - Extract company, role_title, salary_text, experience_level, company_industry, date_posted (yyyy-mm-dd).
    - Leave the field empty if not found.

    Return only valid JSON with keys "skills" and "metadata".
    Return *only* keys actually present in the posting; do not guess.
    """
```


