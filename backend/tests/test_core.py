"""Fast tests that need no LLM or embedding model."""

import re

from app.jsonllm import _extract_json
from app.retrieval import RRF_K, tokenize
from app.tutor import _CITATION_RE


def normalise(text: str) -> str:
    return _CITATION_RE.sub(lambda m: " ".join(f"[Source {n}]" for n in re.findall(r"\d+", m.group(1))), text)


def test_tokenize_lowercases_strips_accents_and_stopwords():
    assert tokenize("La Pondération TF-IDF et les mots vides") == ["ponderation", "tf", "idf", "mots", "vides"]


def test_citation_variants_are_normalised():
    assert normalise("x [Source 1 | page 3].") == "x [Source 1]."
    assert normalise("x [Sources 1, 2]") == "x [Source 1] [Source 2]"
    assert normalise("x [source 2, p. 4]") == "x [Source 2]"
    assert normalise("x [Source 3]") == "x [Source 3]"


def test_extract_json_from_fenced_or_chatty_output():
    assert _extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _extract_json('Voici le JSON : {"a": {"b": 2}} merci') == '{"a": {"b": 2}}'
    assert _extract_json('<think>hmm</think>{"a": 1}') == '{"a": 1}'


def test_rrf_rewards_agreement_between_retrievers():
    # A passage ranked 3rd by both retrievers beats one ranked 1st by only one of them
    both_third = 2 / (RRF_K + 3)
    only_first = 1 / (RRF_K + 1)
    assert both_third > only_first
