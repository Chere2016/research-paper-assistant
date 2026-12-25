"""Draft test questions from random passages with Gemini; every draft is then checked and edited by hand.

For each sampled chunk Gemini writes a question a reader of the collection could ask, a short reference
answer, and an "evidence" quote copied exactly from the passage. The quote lets code check retrieval:
a search is a hit when one of the 5 sources contains the evidence.

Run it with:  uv run python -m src.make_questions    (writes data/question_drafts.json; needs GEMINI_API_KEY)
"""

import json
import random

from google.genai import types
from pydantic import BaseModel, Field

from src.agent import gemini_call
from src.papers import DATA
from src.retrieval import load_chunks

N_DRAFTS = 70  # more than needed: some drafts are dropped in the hand check


class Draft(BaseModel):
    question: str = Field(description="A specific question answered by the passage. Name the method, dataset or "
                          "paper topic instead of saying 'this paper' or 'the authors'.")  # fmt: skip
    answer: str = Field(description="The short correct answer, from the passage only.")
    evidence: str = Field(description="One sentence or phrase copied EXACTLY, character for character, from the "
                          "passage, that contains the answer.")  # fmt: skip
    usable: bool = Field(
        description="False if the passage is a table fragment, references, or has no clear fact."
    )


PROMPT = """Here is a passage from the research paper "{title}" (section "{section}").

{text}

Write one test question for a question-answering system over a collection of about 100 papers on RAG,
LLM agents and LLM evaluation. The question must be answerable from this passage alone, and specific
enough that it points to this paper: mention the method name, benchmark or finding, never "this paper"."""


def main():
    chunks = [c for c in load_chunks() if c.section != "Front matter" and len(c.text.split()) > 150]
    random.seed(0)
    sampled = random.sample(chunks, N_DRAFTS)
    config = types.GenerateContentConfig(
        temperature=0.3,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
        response_json_schema=Draft.model_json_schema(),
    )
    path = DATA / "question_drafts.json"
    drafts = json.loads(path.read_text()) if path.exists() else []  # resume after a stop (e.g. daily limit)
    for number, chunk in enumerate(sampled, 1):
        if number <= len(drafts):
            continue
        reply = gemini_call(PROMPT.format(title=chunk.title, section=chunk.section, text=chunk.text), config)
        draft = Draft.model_validate_json(reply.text)
        found = draft.evidence in chunk.text  # was the quote really copied exactly?
        drafts.append(draft.model_dump() | {"paper": chunk.paper, "section": chunk.section, "page": chunk.page,
                                            "evidence_found": found})  # fmt: skip
        path.write_text(json.dumps(drafts, indent=1, ensure_ascii=False))  # saved after every draft
        print(f"{number:2d} usable={draft.usable!s:5} quote_ok={found!s:5} {draft.question[:90]}", flush=True)


if __name__ == "__main__":
    main()
