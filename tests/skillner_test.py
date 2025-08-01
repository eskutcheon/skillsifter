# tests/skillner_test.py
import os
import json
import argparse
from pprint import pprint
import spacy
from spacy.matcher import PhraseMatcher
# load default skills data base
from skillNer.general_params import SKILL_DB
# import skill extractor
from skillNer.skill_extractor_class import SkillExtractor


def extract_skills(job_description: str) -> dict:
    """ Extract skills from job description text using the skill extractor """
    # init params of skill extractor
    nlp = spacy.load("en_core_web_lg")
    # init skill extractor
    skill_extractor = SkillExtractor(nlp, SKILL_DB, PhraseMatcher)
    # extract skills from text with NER model
    annotations = skill_extractor.annotate(job_description)
    # filter annotations to keep only required fields
    filtered_data = filter_annotations(annotations, job_description)
    return filtered_data

def filter_annotations(annotations, text):
    """ filter the annotations to keep only doc_node_value and score """
    filtered = {}
    result_dict = annotations['results']
    # process full_matches
    if 'full_matches' in result_dict:
        filtered['full_matches'] = []
        for match in result_dict['full_matches']:
            filtered['full_matches'].append({
                "doc_node_value": match['doc_node_value'],
                "score": float(match['score'])
            })
    # process ngram_scored
    if 'ngram_scored' in result_dict:
        filtered['ngram_scored'] = []
        for match in result_dict['ngram_scored']:
            filtered['ngram_scored'].append({
                "doc_node_value": match['doc_node_value'],
                "score": float(match['score'])
            })
    # return the original text and filtered results
    return {"text": text, "results": filtered}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Extract skills from job descriptions')
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--text', help='Job description text')
    input_group.add_argument('--file', help='Path to job description file')
    parser.add_argument('--output', help='Output JSON file path')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    job_description = None
    output_file = args.output or r"results/extracted_skills.json"
    if args.file:
        with open(args.file, 'r', encoding="utf-8") as fptr:
            job_description = fptr.read()
        if not args.output:
            # Use input filename for default output
            output_file = os.path.splitext(os.path.basename(args.file))[0] + "_skills.json"
    else:
        job_description = args.text
    annotations = extract_skills(job_description)
    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        if os.path.exists(args.output):
            renamed = os.path.splitext(args.output)[0] + "_copy.json"
            print(f"Output file {args.output} already exists. Creating copy '{renamed}' instead...")
            args.output = renamed
        with open(args.output, 'w', encoding="utf-8") as fptr:
            json.dump(annotations, fptr, indent=2)
        print(f"Skills extracted and saved to {output_file}")
    else:
        pprint(annotations, indent=2, width=120)