"""Tests for reading papers and building prompts. Fast: no model, PDF or GPU needed."""

from src.papers import Chunk, chunk_section, is_heading
from src.rag import REFUSAL, build_messages, cited_numbers, is_refusal, label
from src.retrieval import header, reciprocal_rank_fusion, words

BODY = 10.0  # body text font size


def test_numbered_bigger_lines_are_headings():
    assert is_heading("3 Method", 12.0, False, BODY)
    assert is_heading("4.2 Retrieval Quality", 10.0, True, BODY)  # same size but bold
    assert is_heading("A.1 Prompt Templates", 11.0, False, BODY)
    assert is_heading("Abstract", 12.0, True, BODY)  # a known name without a number


def test_body_text_is_not_a_heading():
    assert not is_heading("3 Method", 10.0, False, BODY)  # body size, not bold
    assert not is_heading("We retrieve 5 passages for every question in the test set.", 12.0, True, BODY)
    assert not is_heading("2023", 12.0, True, BODY)  # a number alone


def test_chunks_overlap_and_keep_their_start_page():
    parts = [(3, " ".join(f"w{i}" for i in range(200))), (4, " ".join(f"w{i}" for i in range(200, 400)))]
    chunks = chunk_section("2401.00001", "A Paper", "2 Method", parts)
    assert len(chunks) == 2
    assert chunks[0].page == 3 and chunks[1].page == 4  # the second chunk starts at word 250, on page 4
    assert chunks[0].text.split()[-50:] == chunks[1].text.split()[:50]  # 50 words of overlap
    assert all(c.section == "2 Method" and c.paper == "2401.00001" for c in chunks)


def test_tiny_sections_give_no_chunk():
    assert chunk_section("x", "T", "S", [(1, "only a few words here")]) == []


def test_citations_and_refusal():
    assert cited_numbers("A [2]. B [1][2]. C [3, 4].") == [2, 1, 3, 4]
    assert is_refusal(REFUSAL)
    assert not is_refusal("Dense retrieval [1].")


def test_prompt_labels_each_source_with_paper_section_and_page():
    chunk = Chunk("2401.00001", "A Paper", "2 Method", 5, "We use BM25.")
    messages = build_messages("Which retriever?", [(chunk, 0.9)])
    assert messages[1]["content"].startswith("Question: Which retriever?")
    assert '[1] (A Paper, section "2 Method", page 5)\nWe use BM25.' in messages[1]["content"]
    assert label(chunk) == 'A Paper, section "2 Method", page 5'


def test_search_helpers():
    assert words("What is the RAG paper about?") == ["rag", "about"]
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1]])[:2] == [1, 3]
    assert header(Chunk("x", "Title", "1 Intro", 1, "text")) == "Title > 1 Intro\ntext"


def test_small_capitals_and_numbers_on_their_own_line():
    from src.papers import clean, join_numbers

    assert clean("R ELATED W ORKS") == "RELATED WORKS"
    assert clean("A RAG system") == "A RAG system"  # mixed case: left alone
    lines = [(1, "1", 12.0, False), (1, "INTRODUCTION", 12.0, False), (1, "Body text here.", 10.0, False)]
    assert join_numbers(lines, 10.0)[0] == (1, "1 INTRODUCTION", 12.0, False)
