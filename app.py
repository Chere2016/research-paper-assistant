"""The web page: ask the papers (answers with citations) or give the research agent a bigger task.

Run it with:  uv run python app.py     then open http://127.0.0.1:7860 in a browser.
Needs the index (uv run python -m src.retrieval) and Ollama with qwen3:4b-instruct.
The agent can also use Gemini if GEMINI_API_KEY is set. Only one program can open the index at a time.
"""

import os

import gradio as gr

from src import tools
from src.agent import run_gemini, run_local
from src.rag import ask

retriever = tools.retriever()  # load the models once; the agent's tools share the same index


def pdf_link(chunk):
    """The arXiv PDF, opened at the cited page."""
    return f"https://arxiv.org/pdf/{chunk.paper}#page={chunk.page}"


def sources_block(answer):
    """The sources as Markdown: number, paper with a link to the page, section, score, and the passage."""
    if answer.gated:
        return "\n\n*No passage in the papers is close enough to this question, so the model was not asked.*"
    lines = ["\n\n---\n**Sources**"]
    for number, (chunk, score) in enumerate(answer.sources, 1):
        mark = " ✅ cited" if number in answer.cited else ""
        relevance = f" · relevance {score:.2f}" if score is not None else ""
        lines.append(
            f"<details><summary>[{number}] <a href='{pdf_link(chunk)}'>{chunk.title}</a>, "
            f"{chunk.section}, p. {chunk.page}{relevance}{mark}</summary>\n\n{chunk.text}\n</details>"
        )
    lines.append(
        f"\n<sub>{answer.seconds:.1f} s · {answer.input_tokens:,} tokens in, {answer.output_tokens} out</sub>"
    )
    return "\n".join(lines)


def respond(message, history):
    """Chat tab: stream the answer, then add its sources. Each question is answered on its own."""
    text = ""
    for piece in ask(message, retriever, stream=True):
        if isinstance(piece, str):
            text += piece
            yield text
        else:
            yield piece.text + sources_block(piece)


def research(task, model):
    """Agent tab: show every tool call as it happens, then the answer."""
    log = []

    def on_step(step):
        arguments = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items() if v is not None)
        log.append(f"- `{step.tool}({arguments})`")

    agent = run_gemini if model.startswith("Gemini") else run_local
    yield "*Working...*", ""
    run = agent(task, on_step=on_step)
    steps = "\n".join(log) or "- (no tool used)"
    footer = f"\n\n<sub>{run.model_calls} model calls · {run.seconds:.0f} s · stopped: {run.stopped}</sub>"
    yield run.answer + footer, "**Tool calls**\n" + steps


models = ["Qwen3 4B (local)"] + (["Gemini 3.1 Flash-Lite"] if os.environ.get("GEMINI_API_KEY") else [])

with gr.Blocks(title="Paper assistant") as demo:
    gr.Markdown(
        "# Research-paper assistant\nAbout 100 open-licence arXiv papers on retrieval-augmented generation, "
        "LLM agents and LLM evaluation. Answers come only from the papers, with citations to the page."
    )
    with gr.Tab("Ask the papers"):
        gr.ChatInterface(
            respond,
            chatbot=gr.Chatbot(height=620, show_label=False),  # tall enough for an answer and its sources
            examples=[
                "What metrics does Ragas use to evaluate RAG without human labels?",
                "How do papers define hallucination in large language models?",
                "What is the capital of Australia?",
            ],
            cache_examples=False,
        )
    with gr.Tab("Research agent"):
        gr.Markdown("For bigger tasks: summarise a paper, compare papers, or look for newer work on arXiv.")
        task = gr.Textbox(
            label="Task", lines=2, placeholder="Summarise the Ragas paper and its main findings."
        )
        model = gr.Radio(models, value=models[0], label="Model")
        go = gr.Button("Run", variant="primary")
        with gr.Row():
            math = [
                {"left": "$$", "right": "$$", "display": True},
                {"left": "$", "right": "$", "display": False},
            ]
            answer = gr.Markdown(latex_delimiters=math)  # the model writes formulas like $F = |V| / |S|$
            steps = gr.Markdown()
        go.click(research, [task, model], [answer, steps])
        gr.Examples(
            [
                "Summarise the Ragas paper: what it measures and how.",
                "Compare how two papers in the collection detect hallucinations.",
                "Find the newest arXiv papers about agentic RAG evaluation.",
            ],
            inputs=task,
        )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")  # only this computer can open the page
