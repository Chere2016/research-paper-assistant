"""A small check of the research agent with the local model (no API calls).

Each task names papers by their title, not their arXiv id, so the agent has to find them first. Checked
in code, for every task:
  found     the agent opened every paper the task is about (a tool call with that paper's id)
  answered  it finished on its own, not stopped by the step limit or a repeated call
and the number of model calls, tool calls and seconds. Answer quality was graded by the judge in
src/evaluate.py; here we only check that the agent works its way to the right papers.

  uv run python -m src.evaluate_agent        10 tasks, ~5 minutes
"""

import json

from src.agent import run_local
from src.evaluate import RESULTS

# (task, the arXiv ids the agent must open)
TASKS = [
    ("Summarise the Ragas paper in three sentences.", ["2309.15217"]),
    ("What are the main conclusions of the GRAG graph retrieval-augmented generation paper?", ["2405.16506"]),
    (
        "What datasets does the Lynx hallucination evaluation model paper use for its benchmark?",
        ["2407.08488"],
    ),
    ("Summarise the method of the RAGO paper on serving retrieval-augmented generation.", ["2503.14649"]),
    ("What problem does the paper 'The Pitfalls of Defining Hallucination' discuss?", ["2401.07897"]),
    ("What are the key insights of the paper 'RAG vs. GraphRAG: A Systematic Evaluation'?", ["2502.11371"]),
    ("How does the AutoTool paper select tools for an agent?", ["2512.13278"]),
    ("What does the Reefknot benchmark measure, and how was it built?", ["2408.09429"]),
    ("Compare how the Ragas paper and the Lynx paper evaluate hallucinations.", ["2309.15217", "2407.08488"]),
    ("Compare the goals of the GRAG paper and the RAG vs. GraphRAG paper.", ["2405.16506", "2502.11371"]),
]


def main():
    rows = []
    for task, targets in TASKS:
        run = run_local(task)
        opened = {step.arguments.get("paper") for step in run.steps} - {None}
        row = {
            "task": task, "targets": targets, "opened": sorted(opened),
            "found": all(t in opened for t in targets), "answered": run.stopped == "answered",
            "stopped": run.stopped, "model_calls": run.model_calls, "tool_calls": len(run.steps),
            "tools": [step.tool for step in run.steps], "seconds": round(run.seconds, 1), "answer": run.answer,
        }  # fmt: skip
        rows.append(row)
        print(
            f"found={row['found']!s:5} {run.stopped:12} calls={run.model_calls} {run.seconds:5.1f}s  {task}"
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "agent_tasks.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    n = len(rows)
    print(f"found the right papers {sum(r['found'] for r in rows)}/{n}, answered {sum(r['answered'] for r in rows)}/{n}, "
          f"mean model calls {sum(r['model_calls'] for r in rows) / n:.1f}, "
          f"mean seconds {sum(r['seconds'] for r in rows) / n:.1f}")  # fmt: skip


if __name__ == "__main__":
    main()
