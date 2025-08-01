
"""BERTopic wrapper specialised for *short* skill strings.
     Usage:
         tc = TopicCategoriser(label_map={0:"Programming / Languages", 1:"Cloud & DevOps"})
         tc.fit(["Python", "AWS", "Terraform", ...])   # one-off; persist model
         tc.categorise(["Django", "Kubernetes" ])  -> [{"name":"Django","category":"Programming / Frameworks","confidence":0.83}, ...]
"""


import re
import os
import json
from tqdm import tqdm
import pathlib
import joblib
import numpy as np
from termcolor import colored
from collections import deque
from typing import List, Tuple, Dict, Any, Optional, Union
# NLP topic models and backends
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer



_DEFAULT_MODEL = "all-MiniLM-L6-v2"
# TODO: try a more powerful backbone model if needed, e.g. "all-distilroberta-v1"
    # try embedding_model = "allenai/scibert_scivocab_uncased" # for scientific papers or domain-specific texts


# BERTopic old notes:
# TODO: also experiment with `zeroshot_topic_list` or `seed_topic_list`
# TODO: experiment with `ctfidf_model` for custom ClassTfidfTransformer and
    # `representation_model` to fine-tune the topic representations from c-TF-IDF. Models from bertopic.representation
# TODO: also try replacing the default vectorizer model, like sklearn.feature_extraction.text.CountVectorizer
    # custom_vectorizer = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[A-Za-z]+\b")


class TopicCategoriser:
    MAX_PHRASE_LENGTH = 4  # max number of words in a phrase to extract (e.g. 1 for unigrams, 2 for bigrams, etc.)
    def __init__(
        self,
        label_map: Union[Dict[int, str], None] = None,
        model_name: str = _DEFAULT_MODEL,
        model_path: str | pathlib.Path | None = None,
        candidate_labels: Optional[List[str]] = None,
        nr_topics: Union[int, str, None] = "auto",  # can be an integer for number of topics or "auto" for automatic topic reduction
        min_conf = 0.1,  # threshold for sorting topic confidence scores
    ):
        """
            :param model_name: e.g. "all-MiniLM-L6-v2" (for the underlying sentence-transformer in BERTopic)
            :param candidate_labels: list of candidate labels for zero-shot topic modeling
            :param nr_topics: If you want to reduce the number of topics, you can set nr_topics to something like "auto" or an integer.
            :param min_conf: threshold for sorting topic confidence scores
        """
        self.label_map = label_map or {}
        # set the confidence threshold for topic probabilities
        self.min_conf = min_conf
        if model_path and pathlib.Path(model_path).exists():
            self.topic_model: BERTopic = joblib.load(model_path)
        else:
            self.topic_model = BERTopic(
                nr_topics = nr_topics, # can be an integer for number of topics or "auto" for automatic topic reduction
                # list of candidate labels for zero-shot topic modeling; seed topic list would be better to use, but it requires separation by topics
                zeroshot_topic_list = candidate_labels if candidate_labels else None, # convert empty list to None
                embedding_model = SentenceTransformer(model_name),
                calculate_probabilities = True,
                n_gram_range = (1, self.MAX_PHRASE_LENGTH),  # unigrams, bigrams, and trigrams
                verbose = True
            )
            if model_path:
                self._model_path = pathlib.Path(model_path)
        # sentence-transformers caches anyway; nothing else to init

    def fit(self, skills: List[str]):
        """ One-time training on a corpus of skill strings. """
        docs = [s.lower() for s in skills]
        self.topic_model.fit(docs)
        if hasattr(self, "_model_path"):
            joblib.dump(self.topic_model, self._model_path)

    def categorise(self, skills: List[str]) -> List[Dict[str, Any]]:
        """ return results formatted by the schema: list[ {name, category, confidence} ] """
        topics, probs = self.topic_model.transform([s.lower() for s in skills])
        out: List[Dict[str, Any]] = []
        for skill, topic_id, prob in zip(skills, topics, probs):
            conf = float(prob.max()) if isinstance(prob, np.ndarray) else 0.0
            cat = self.label_map.get(topic_id, f"Topic-{topic_id}") if topic_id != -1 else "Uncategorised"
            out.append({"name": skill, "category": cat, "confidence": round(conf, 3)})
        return [d for d in out if d["confidence"] >= self.min_conf]


    # def _add_topics_to_entries(self, entries: List[Dict[str, Any]], all_topics: Dict[str, Tuple[str, float]], topics: List[int], probs: np.ndarray) -> None:
    #     print("shape of probabilities: ", probs.shape)
    #     for entry, topic_id, prob in zip(entries, topics, probs):
    #         # Calculate the highest topic probability
    #         topic_prob = round(float(prob.max()), 4) if topic_id != -1 else 0.0
    #         # Mark as outlier if below the threshold
    #         if topic_id == -1 or topic_prob < self.min_conf:
    #             entry["topic_id"] = -1
    #             entry["topic_prob"] = 0.0
    #             entry["topic_keywords"] = {}
    #         else:
    #             # Assign topic ID and probability
    #             entry["topic_id"] = topic_id
    #             entry["topic_prob"] = topic_prob
    #             # Retrieve and refine keywords for the topic
    #             word_tuples = all_topics.get(topic_id, [])
    #             entry["topic_keywords"] = self.refine_keywords(word_tuples, min_score=self.min_conf)


    # def fit_transform_entries(self, entries: List[Dict[str, Any]]) -> None:
    #     """
    #         1. Optionally fetch text for each entry (if we have an internet connection).
    #         2. Construct a doc for each entry, applying domain filtering and max token truncation.
    #         3. Run BERTopic .fit_transform(...) on the entire corpus.
    #         4. Assign each entry's topic_id + top topic keywords in the 'topic_keywords' field.
    #     """
    #     corpus = []
    #     for e in tqdm(entries, desc="Cleaning Entries for Corpus"):
    #         raw_text = e.get("clean_text", "")
    #         corpus.append(raw_text.strip())  # add the cleaned text to the corpus
    #     # Run .fit_transform
    #     print(colored("Fitting corpus to the topic model...", color="green"))
    #     # topics: List[int], probs: np.ndarray
    #     topics, probs = self.topic_model.fit_transform(corpus)
    #     all_topics = self.topic_model.get_topics()  # dict: {topic_id -> [(word, weight), ...], ...}
    #     # Store topic_id & topic keywords
    #     self._add_topics_to_entries(entries, all_topics, topics, probs)


    # def run(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    #     """ convenience method that calls fit_transform_entries(...) and returns the updated entries """
    #     self.fit_transform_entries(entries)
    #     return entries

    # def generate(self, entry: Dict[str, Any]) -> Dict[str, Any]:
    #     """ Satisfies the 'BaseKeywordModel' interface. But BERTopic doesn't do doc-by-doc extraction, so do nothing here. """
    #     return entry