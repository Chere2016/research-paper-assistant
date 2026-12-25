"""The LLM judge from the evaluation lab: Gemini grades one answer for faithfulness, relevance and correctness.

Gemini is a different, larger model than the local Qwen3 4B that writes the answers. In the evaluation
lab it agreed with my hand labels on 17 of 20 faithfulness judgments and caught every real error.
"""

from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from src.agent import gemini_call


class Verdict(BaseModel):
    """What the judge must return. The reasons come first, so the model explains before it decides."""

    unsupported_claims: list[str] = Field(
        description="Every claim in the answer that the sources do not state. Empty if all are supported."
    )
    reasoning: str = Field(description="One or two sentences explaining the three grades.")
    faithful: bool = Field(description="True if every claim in the answer is supported by the sources.")
    relevant: bool = Field(description="True if the answer addresses the question that was asked.")
    correct: Literal["correct", "partial", "wrong"] = Field(
        description="Compared with the reference answer: all key facts, only some, or wrong/missing."
    )


SYSTEM = """You grade answers from a question-answering system that must answer ONLY from the numbered sources it was given.

Grade three things:
1. faithful: is EVERY claim in the answer stated in the sources? Background facts, explanations or
   details that are not in the sources are unsupported, even if they are true in the real world.
   List each unsupported claim. Citation numbers like [1] are not claims. An answer that only says
   "I don't know" is faithful.
2. relevant: does the answer address the question that was asked? "I don't know" is not relevant.
3. correct: compare with the reference answer. "correct" = it has the key facts of the reference;
   "partial" = some key facts, or a key fact is vague; "wrong" = key facts missing or contradicted,
   or the answer is "I don't know". Extra true details do not make an answer wrong.

Reply with JSON only."""


def judge_prompt(question, reference, sources, answer):
    """The user message: everything the judge needs to see."""
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(sources, 1))
    return (
        f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\n"
        f"SOURCES GIVEN TO THE SYSTEM:\n{numbered}\n\nANSWER TO GRADE:\n{answer}"
    )


def judge(question, reference, sources, answer):
    """One Gemini call, paced for the free tier and retried on temporary errors."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
        response_json_schema=Verdict.model_json_schema(),  # the server can only write JSON that fits
    )
    reply = gemini_call(judge_prompt(question, reference, sources, answer), config)
    return Verdict.model_validate_json(reply.text)


def scores(verdict):
    """Numbers from a verdict: 1 = good, 0 = bad (correctness: partial = 0.5)."""
    return {
        "faithfulness": float(verdict.faithful),
        "relevance": float(verdict.relevant),
        "correctness": {"correct": 1.0, "partial": 0.5, "wrong": 0.0}[verdict.correct],
    }
