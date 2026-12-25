"""Measure the assistant, one improvement at a time.

Five setups, each adding one change to the one before:

  1 baseline     dense search (embeddings only) on the plain chunk text, prompt v1
  2 hybrid       + BM25 keyword search merged with the embeddings (RRF)
  3 header       + every chunk embedded with "paper title > section" in front
  4 rerank       + the bge cross-encoder reorders the top 20, and a score gate refuses hopeless questions
  5 strict       + the stricter prompt from the evaluation lab

Two phases, because the judge has a daily limit and the answers don't need it:

  uv run python -m src.evaluate answers      every question through every setup (local model, ~25 min)
  uv run python -m src.evaluate judge        MLflow GenAI evaluation with the Gemini judge (~250 calls)
  uv run python -m src.evaluate regrade      rebuild the summary from the saved grades (no API calls)

Retrieval and refusals are checked in code: a retrieval hit means a source contains the question's
evidence quote; an out-of-scope question is handled right when the answer is a refusal.
A refusal of an answerable question is graded in code too: the judge was too kind to "I don't know"
(it gave full marks for refusing politely), so a refusal scores faithful 1, relevant 0, correct 0.
"""

import json
import os
import re
import sys

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")  # one at a time: the judge is paced anyway
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")

import pandas as pd

from src.papers import DATA, LAB
from src.rag import label

RESULTS = LAB / "outputs" / "results"
SETUPS = {
    "1 baseline": {"mode": "dense", "collection": "plain", "prompt": "v1", "gate": None},
    "2 hybrid": {"mode": "hybrid", "collection": "plain", "prompt": "v1", "gate": None},
    "3 header": {"mode": "hybrid", "collection": "header", "prompt": "v1", "gate": None},
    "4 rerank": {"mode": "hybrid+rerank", "collection": "header", "prompt": "v1", "gate": 0.05},
    "5 strict": {"mode": "hybrid+rerank", "collection": "header", "prompt": "v2", "gate": 0.05},
}


def squash(text):
    """Lowercase letters and digits only, so line breaks, hyphens and spaces from the PDF don't matter."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_hit(evidence, sources):
    """True if one of the source texts contains the evidence quote."""
    return any(squash(evidence) in squash(text) for text in sources)


# grades of an "I don't know" answer: it claims nothing false, but it does not answer the question
REFUSAL_GRADES = {"gemini_faithfulness": 1.0, "gemini_relevance": 0.0, "gemini_correctness": 0.0}


def load_questions():
    return json.loads((LAB / "questions.json").read_text(encoding="utf-8"))


def answers():
    """Run every question through every setup and save the answers with their sources."""
    from src.rag import answer
    from src.retrieval import Retriever

    retriever = Retriever()
    questions = load_questions()
    for name, setup in SETUPS.items():
        rows = []
        for q in questions:
            options = {k: v for k, v in setup.items() if k != "prompt" and k != "gate"}
            result = answer(q["question"], retriever, prompt=setup["prompt"], gate=setup["gate"], **options)
            sources = [c.text for c, _ in result.sources]
            rows.append({
                "id": q["id"], "type": q["type"], "question": q["question"], "answer": result.text,
                "refused": result.refused, "gated": result.gated, "cited": result.cited,
                "hit": is_hit(q["evidence"], sources) if q["type"] != "out_of_scope" else None,
                "sources": sources, "labels": [label(c) for c, _ in result.sources],
                "seconds": round(result.seconds, 2), "output_tokens": result.output_tokens,
            })  # fmt: skip
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"answers_{name.replace(' ', '_')}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        answerable = [r for r in rows if r["type"] != "out_of_scope"]
        print(f"{name}: hit@5 {sum(r['hit'] for r in answerable)}/{len(answerable)}, "
              f"out-of-scope refused {sum(r['refused'] for r in rows if r['type'] == 'out_of_scope')}", flush=True)  # fmt: skip
    retriever.close()


def judge_all():
    """MLflow GenAI evaluation of the saved answers to answerable questions: retrieval hit (code) and the
    Gemini judge. Out-of-scope questions are scored in code: the answer must be a refusal."""
    import mlflow
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    from src.judge import judge, scores

    mlflow.set_tracking_uri(f"sqlite:///{DATA / 'mlflow.db'}")
    mlflow.set_experiment("paper-assistant")
    questions = {q["id"]: q for q in load_questions()}

    @scorer
    def retrieval_hit(outputs):
        """1 if one of the 5 sources contains the evidence quote (checked in code)."""
        return Feedback(value=float(outputs["hit"]))

    @scorer(name="gemini_judge")
    def gemini_judge(inputs, outputs, expectations):
        if outputs["refused"]:  # graded in code, without a Gemini call (see the top of this file)
            return [
                Feedback(name=k, value=v, rationale="Refusal, graded in code.")
                for k, v in REFUSAL_GRADES.items()
            ]
        verdict = judge(inputs["question"], expectations["reference"], outputs["sources"], outputs["answer"])
        return [
            Feedback(name=f"gemini_{k}", value=v, rationale=verdict.reasoning)
            for k, v in scores(verdict).items()
        ]

    for name, setup in SETUPS.items():
        path = RESULTS / f"answers_{name.replace(' ', '_')}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        answerable = [r for r in rows if r["type"] != "out_of_scope"]
        data = [{
            "inputs": {"question": r["question"], "id": r["id"]},  # the id lets us match grades to questions
            "outputs": {k: r[k] for k in ("answer", "sources", "refused", "hit")},
            "expectations": {"reference": questions[r["id"]]["answer"]},
        } for r in answerable]  # fmt: skip
        outside = [r for r in rows if r["type"] == "out_of_scope"]
        with mlflow.start_run(run_name=name):
            mlflow.log_params(setup)
            mlflow.log_metric("out_of_scope_refused", sum(r["refused"] for r in outside) / len(outside))
            result = mlflow.genai.evaluate(data=data, scorers=[retrieval_hit, gemini_judge])
        table = result.result_df
        # one "<name>/value" column per score; "reference/value" is the expected answer (text), not a score
        score_columns = [c for c in table.columns if c.endswith("/value") and c != "reference/value"]
        grades = table[score_columns].rename(columns=lambda c: c.removesuffix("/value"))
        grades.insert(
            0, "id", [request["id"] for request in table["request"]]
        )  # matched by id, not row order
        grades.to_csv(RESULTS / f"grades_{name.replace(' ', '_')}.csv", index=False)
    regrade()


def regrade():
    """Read the saved answers and grades, apply the refusal rule, and write the per-setup means."""
    summary = {}
    for name in SETUPS:
        stem = name.replace(" ", "_")
        rows = [json.loads(line) for line in (RESULTS / f"answers_{stem}.jsonl").read_text().splitlines()]
        grades = pd.read_csv(RESULTS / f"grades_{stem}.csv").set_index("id")
        grades.columns = [c.removesuffix("/value") for c in grades.columns]  # older files kept the suffix
        refused = [r["id"] for r in rows if r["type"] != "out_of_scope" and r["refused"]]
        for column, value in REFUSAL_GRADES.items():
            grades.loc[refused, column] = value
        grades.reset_index().to_csv(RESULTS / f"grades_{stem}.csv", index=False)
        answerable = [r for r in rows if r["type"] != "out_of_scope"]
        outside = [r for r in rows if r["type"] == "out_of_scope"]
        values = grades.mean(numeric_only=True).to_dict()
        values["out_of_scope_refused"] = sum(r["refused"] for r in outside) / len(outside)
        values["answerable_refused"] = sum(r["refused"] for r in answerable) / len(answerable)
        values["seconds"] = sum(r["seconds"] for r in rows) / len(rows)
        summary[name] = {k: round(v, 3) for k, v in values.items()}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print(pd.DataFrame(summary).T)


if __name__ == "__main__":
    {"answers": answers, "judge": judge_all, "regrade": regrade}[sys.argv[1]]()
