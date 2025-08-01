from spacy import load
_nlp = load("en_core_web_md", disable=["tagger","parser","lemmatizer"])


def extract_spans(text: str) -> list[tuple[str, int, int]]:
    """ Extract spans of text that are not stop words or punctuation """
    doc = _nlp(text)
    return [
        (token.text, token.idx, token.idx + len(token.text))
        for token in doc if not token.is_stop and not token.is_punct
    ]