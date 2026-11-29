"""Retriever tests. Retrieval is deterministic, so its quality is gated offline for free."""

import pytest

from app.retriever import Retriever, load_chunks, stem, tokenize
from evalkit.datasets import load_cases

pytestmark = pytest.mark.offline


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_every_policy_section_becomes_one_chunk():
    chunks = load_chunks()
    policy_ids = [c.heading.rsplit("(", 1)[1].rstrip(")") for c in chunks]
    assert len(chunks) == 17
    assert len(set(policy_ids)) == len(policy_ids)
    assert all(pid.startswith("POL-") for pid in policy_ids)


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the Return window?!") == ["return", "window"]


@pytest.mark.parametrize(
    "words",
    [
        ("ship", "ships", "shipping", "shipped"),
        ("international", "internationally"),
        ("deliver", "delivery", "delivered", "deliveries"),
        ("refund", "refunds", "refunded"),
    ],
)
def test_word_forms_stem_to_the_same_token(words):
    assert len({stem(word) for word in words}) == 1, {word: stem(word) for word in words}


def test_unrelated_query_returns_nothing(retriever):
    assert retriever.retrieve("zebra quantum volcano") == []


@pytest.mark.parametrize("case", load_cases("rag", suite="full"), ids=lambda c: c["id"])
def test_rag_golden_policy_is_retrieved_in_top_3(case, retriever):
    rendered = "\n".join(c.render() for c in retriever.retrieve(case["input"], top_k=3))
    for policy_id in case["expected_policy_ids"]:
        assert policy_id in rendered, f"{policy_id} not in top 3 for {case['input']!r}"


@pytest.mark.parametrize("case", load_cases("correctness", suite="full"), ids=lambda c: c["id"])
def test_correctness_golden_policy_is_retrieved_in_top_3(case, retriever):
    rendered = "\n".join(c.render() for c in retriever.retrieve(case["input"], top_k=3))
    for policy_id in case["policy_ids"]:
        assert policy_id in rendered, f"{policy_id} not in top 3 for {case['input']!r}"


@pytest.mark.xfail(strict=True, reason="Known limitation: keyword retrieval misses paraphrases with no shared words")
def test_paraphrase_without_shared_keywords():
    # "deliver ... Dubai" shares no terms with "ships only within India / International addresses".
    # A semantic (embedding) retriever would fix this. strict=True makes the test fail
    # loudly once it starts passing, so the limitation note can't go stale.
    rendered = "\n".join(c.render() for c in Retriever().retrieve("Can you deliver to my sister in Dubai?", top_k=3))
    assert "POL-SHP-04" in rendered


def test_weak_matches_are_dropped_for_a_single_policy_question(retriever):
    chunks = retriever.retrieve("How fast is express delivery and what does it cost?")
    assert chunks[0].heading.endswith("(POL-SHP-01)")
    assert len(chunks) < 3


def test_two_part_question_keeps_both_policies(retriever):
    rendered = "\n".join(c.render() for c in retriever.retrieve("How long is the laptop warranty, and can I pay for it with no-cost EMI?"))
    assert "POL-WAR-01" in rendered and "POL-PAY-02" in rendered
