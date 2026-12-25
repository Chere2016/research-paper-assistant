"""Answer a question from the papers: find sources, put them in the prompt, answer with citations.

The model sees 5 numbered chunks, each labelled with its paper, section and page. It must answer only from
them, cite them by number, and say it doesn't know when they don't hold the answer.
"""

import re
import time
from dataclasses import dataclass, field

import ollama

LLM = "qwen3:4b-instruct"  # local model, run by Ollama
REFUSAL = "I don't know based on these papers."
GATE = 0.05  # below this reranker score (0 to 1) nothing is relevant: refuse without calling the model

PROMPTS = {
    # v1: the prompt of the RAG lab
    "v1": f"""You answer questions about research papers using only the numbered sources below the question.
Rules:
- Use only facts that are written in the sources. Do not add facts from your own memory.
- After every sentence, cite the sources it comes from, like [1] or [2][4].
- Keep the answer short: one to three sentences.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}""",
    # v2: the stricter prompt that raised faithfulness in the evaluation lab
    "v2": f"""You answer questions about research papers using only the numbered sources below the question.
Rules:
- Answer only what the question asks. Do not explain why, add background, or describe related ideas.
- Every sentence must state something that is written in a source, and end with its citation, like [1] or [2][4].
- If a fact is not in the sources, leave it out, even if you know it is true.
- Keep the answer short: one to three sentences.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}""",
}


@dataclass
class Answer:
    """One answer with everything needed to show it and to check it."""

    question: str
    text: str
    sources: list = field(default_factory=list)  # (Chunk, reranker score) pairs, numbered from 1
    refused: bool = False
    gated: bool = False  # True if we refused before calling the model
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cited(self):
        return cited_numbers(self.text)


def label(chunk):
    """How a source is named: paper title, section and page."""
    return f'{chunk.title}, section "{chunk.section}", page {chunk.page}'


def build_messages(question, sources, prompt="v2"):
    """The rules, then the question and its numbered sources."""
    blocks = "\n\n".join(f"[{i}] ({label(chunk)})\n{chunk.text}" for i, (chunk, _) in enumerate(sources, 1))
    user = f"Question: {question}\n\nSources:\n\n{blocks}"
    return [{"role": "system", "content": PROMPTS[prompt]}, {"role": "user", "content": user}]


def cited_numbers(text):
    """Citations such as [1], [2][4] or [1, 3] in an answer, in order, without repeats."""
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in re.split(r"\s*,\s*", group):
            if int(number) not in numbers:
                numbers.append(int(number))
    return numbers


def is_refusal(text):
    return "don't know" in text.lower() or "do not know" in text.lower()


def ask(question, retriever, prompt="v2", gate=GATE, stream=False, **search):
    """Answer a question. With stream=True, yields pieces of text and then the finished Answer.
    Extra keyword arguments go to retriever.search (mode, collection, papers)."""
    started = time.perf_counter()
    sources = retriever.search(question, k=5, **search)
    best = sources[0][1] if sources and sources[0][1] is not None else 1.0
    if not sources or (gate is not None and best < gate):
        answer = Answer(
            question, REFUSAL, sources, refused=True, gated=True, seconds=time.perf_counter() - started
        )
        yield from ([REFUSAL, answer] if stream else [answer])
        return
    reply = ollama.chat(
        model=LLM,
        messages=build_messages(question, sources, prompt),
        options={"temperature": 0, "num_ctx": 6144},  # temperature 0: the same answer every time
        keep_alive="10m",
        stream=True,
    )
    text, last = "", None
    for piece in reply:
        text += piece["message"]["content"]
        last = piece
        if stream:
            yield piece["message"]["content"]
    answer = Answer(question, text.strip(), sources, refused=is_refusal(text))
    answer.seconds = time.perf_counter() - started
    answer.input_tokens, answer.output_tokens = last["prompt_eval_count"], last["eval_count"]
    yield answer


def answer(question, retriever, **options):
    """The finished Answer, without streaming."""
    return list(ask(question, retriever, **options))[-1]
