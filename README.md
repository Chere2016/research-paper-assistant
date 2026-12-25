# Paper assistant: RAG chat and research agent over arXiv papers

A question-answering assistant for 100 open-licence research papers on retrieval-augmented generation (RAG),
LLM agents and LLM evaluation. It answers with citations (paper, section, page, with a link to the PDF page),
says "I don't know" when the papers don't hold the answer, and has a research agent that can find, open and
compare papers. The same tools are served over MCP, so other AI apps can use them. Every design choice is
measured: five setups on a hand-checked test set, graded in code and by an LLM judge, tracked in MLflow.

Runs on a laptop: a local 4B model (Qwen3 via Ollama) on an 8 GB GPU, with Gemini as an optional API model.

![Chat with citations](outputs/chat_app.png)

## Results

| Setup (each adds one change) | Retrieval hit@5 | Correct | Faithful | Answerable refused | Out-of-scope refused | Seconds |
|---|---|---|---|---|---|---|
| 1 dense search (embeddings) | 0.80 | 0.87 | 0.86 | 0.08 | 0.80 | 3.0 |
| 2 + BM25 keyword search (hybrid) | 0.86 | 0.94 | 0.92 | 0.00 | 0.80 | 3.0 |
| 3 + "title > section" header in each chunk | 0.90 | 0.96 | 0.92 | 0.02 | 0.70 | 2.8 |
| 4 + cross-encoder reranker and score gate | **0.98** | 0.92 | 0.86 | 0.00 | 0.70 | 3.3 |
| 5 + stricter answer prompt (final) | **0.98** | 0.95 | 0.88 | 0.00 | 0.70 | 3.3 |

50 answerable questions from 43 papers and 10 out-of-scope questions. Retrieval hit@5 = one of the 5
sources contains the exact quote that answers the question (checked in code). Correct and faithful are
graded by Gemini 3.1 Flash-Lite as the judge; one answer moves a score by 0.02.

![Results by setup](outputs/results_by_setup.png)

**What I learned from the numbers**
- **Search was the bottleneck.** The right passage reached the model for 80% of questions with embeddings
  alone and for 98% after keyword search, chunk headers and reranking. Keyword search finds exact names
  (benchmarks, models, numbers) that embeddings blur.
- **Better search turned refusals into answers.** The baseline refused 4 answerable questions because the
  passage was missing; the final setup refuses none.
- **Answer quality stayed flat, within noise.** When the model gets the right passage it answers well
  (correct 0.87 to 0.96). The remaining unfaithful answers add small unsupported details: what a metric
  means, a percentage difference the model calculated itself.
- **The judge had to be checked.** It gave "I don't know" full marks for correctly saying the sources lacked
  the answer, against its own instructions. Refusals are now graded in code. Without that fix the baseline
  looked as correct (0.95) as the final setup.
- **Research agent:** on 10 tasks that name papers by title, it opened the right papers in 8 and finished
  on its own in all 10 (mean 3.7 model calls, 5.9 s). A guardrail that sends the model back once when it
  answers without using any tool raised this from 7 to 8.

Full report with every failure: [notebooks/report.ipynb](notebooks/report.ipynb).

## How it works

### RAG in one picture

RAG (retrieval-augmented generation) means: first **find** the passages that answer the question, then let
the model **write** the answer from them only. The model doesn't have to remember the papers, and every
claim can be checked against a source.

```mermaid
flowchart LR
    Q[Question] --> D[Dense search<br/>Qwen3-Embedding-0.6B<br/>Qdrant]
    Q --> K[Keyword search<br/>BM25]
    D --> F[Merge the two lists<br/>reciprocal rank fusion<br/>top 20]
    K --> F
    F --> R[Reranker<br/>bge-reranker-v2-m3<br/>top 5]
    R --> G{Best score<br/>above gate?}
    G -- no --> X["I don't know based on these papers."]
    G -- yes --> P[Prompt: 5 numbered sources<br/>+ rules: cite, or say you don't know]
    P --> L[Qwen3 4B<br/>Ollama, local GPU]
    L --> A[Answer with citations<br/>+ source cards with PDF page links]
```

- **Dense search** turns text into vectors (embeddings) so passages with similar meaning are close.
- **BM25** scores passages by shared words, weighted by how rare the words are.
- **Reciprocal rank fusion** merges two ranked lists by position, so their different scores don't need to match.
- **A cross-encoder** reads the question and a passage together and scores how well it answers. It is more
  accurate than embeddings but too slow for 2,688 chunks, so it only reorders the top 20.
- **The score gate** refuses before calling the model when even the best passage scores very low.

### From PDFs to chunks

```mermaid
flowchart LR
    A[arXiv API<br/>topic searches] --> B[Licence check<br/>keep Creative Commons only] --> C[100 PDFs]
    C --> D[PyMuPDF: text with font sizes] --> E[Find headings<br/>font, length, numbering] --> F[1,173 sections]
    F --> G[300-word chunks, 50 overlap<br/>with page numbers] --> H[2,688 chunks<br/>embedded twice: plain and with header]
```

Each chunk keeps its paper, section and page, so an answer can cite "Ragas, section 3, page 4" and link to
that page. The reference lists are dropped: they match many searches without answering anything.

### The research agent and MCP

Some requests need several steps: "summarise paper X" or "compare how papers A and B evaluate faithfulness".
The agent is a loop written by hand (no framework), so every step is visible and tested.

```mermaid
flowchart LR
    T[Task] --> M[Model] -->|asks for tools| C[Check arguments<br/>run the tool] --> M
    M -->|no more tools| A[Final answer]
    C -.->|step limit or repeated call| S[One last call without tools]
    S --> A
```

Tools: `find_papers` (by title and abstract), `paper_info`, `read_section`, `search_papers` (the RAG search,
optionally inside one paper) and `search_arxiv` (newer papers online). Guardrails: a step limit, an input
check on the task and on every tool argument, a stop when the same call repeats, and one nudge back to the
tools if the model answers before looking. The same tools run as an **MCP server**
([src/mcp_server.py](src/mcp_server.py)), the standard way for desktop chat apps, IDE assistants and other
agents to call tools in another program; [src/mcp_client_demo.py](src/mcp_client_demo.py) shows a client.

![Research agent](outputs/agent_app.png)

### How it is measured

1. **Test questions** ([questions.json](questions.json)): Gemini drafted 70 questions from random passages,
   each with a reference answer and an exact evidence quote; I checked every draft by hand and kept 50.
   Plus 10 out-of-scope questions that must be refused.
2. **Answers** (`src.evaluate answers`): every question through every setup with the local model.
3. **Grades** (`src.evaluate judge`): MLflow GenAI evaluation. Retrieval hits and refusals are checked in
   code; faithfulness, relevance and correctness come from the Gemini judge (a different, larger model than
   the one answering). In an earlier lab this judge agreed with my hand labels on 17 of 20 answers.
4. **Agent** (`src.evaluate_agent`): 10 tasks, checked in code.

## Project layout

| Path | What it does |
|---|---|
| [get_data.py](get_data.py) | finds open-licence papers on arXiv and downloads them |
| [src/papers.py](src/papers.py) | PDF to sections and chunks, with page numbers |
| [src/retrieval.py](src/retrieval.py) | builds the index; dense, BM25, hybrid and reranked search |
| [src/rag.py](src/rag.py) | prompt, answer, citations, refusal |
| [src/tools.py](src/tools.py), [src/agent.py](src/agent.py) | agent tools and the agent loop (local and Gemini) |
| [src/mcp_server.py](src/mcp_server.py) | the tools as an MCP server |
| [src/make_questions.py](src/make_questions.py), [src/judge.py](src/judge.py), [src/evaluate.py](src/evaluate.py), [src/evaluate_agent.py](src/evaluate_agent.py) | test set, judge, evaluation |
| [app.py](app.py) | Gradio web app: chat tab and research agent tab |
| [tests/](tests) | 16 tests (PDF parsing, tools, agent loop with a fake model); run in CI |

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and an NVIDIA GPU with
about 8 GB (it also runs on CPU, slowly).

```bash
uv sync                                   # install the dependencies
ollama pull qwen3:4b-instruct             # the local model (2.5 GB)
uv run python get_data.py                 # ~30 min: arXiv asks for one request every 3 seconds
uv run python -m src.papers               # PDFs -> data/chunks.jsonl
uv run python -m src.retrieval            # build the search index (~2 min on a GPU)
uv run python app.py                      # open http://127.0.0.1:7860
```

Optional, with a free Gemini API key in the `GEMINI_API_KEY` environment variable: the Gemini agent in the
app, `python -m src.make_questions` and `python -m src.evaluate judge`. Keys are only read from the
environment, never stored in files.

```bash
uv run python -m src.evaluate answers     # ~25 min, local model only
uv run python -m src.evaluate judge       # ~250 Gemini calls (free tier: 500 a day)
uv run python -m src.evaluate_agent       # ~1 min
uv run python -m src.mcp_client_demo      # the MCP server, called by a client
uv run pytest                             # tests
```

The papers are not in this repo; `get_data.py` downloads the same kind of set. Results can differ slightly:
arXiv search results change over time.

## Limitations and next steps

**Limitations**
- **Small test set.** 50 answerable questions: one answer is 2 points, so differences under about 0.06 are
  noise. The questions were drafted from single passages, so they test lookup more than synthesis.
- **Questions about things the papers only mention.** 3 of 10 out-of-scope questions were answered from a
  passing mention (a cost table with GPT-4o prices, a video paper describing diffusion). One answer mixed up
  GPT-4 and GPT-4o. The score gate only stops questions far from every paper.
- **The agent sometimes skips reading.** In 2 of 10 tasks it found the right paper but described it from the
  one-line search result instead of opening it. Prompt rules did not fix this for a 4B model.
- **PDF parsing.** Headings are guessed from fonts; about 7 of 100 papers come out with poor sections (two
  columns merged, headings missed). Tables and formulas are read as plain text.
- **Licences.** Only Creative Commons papers are used (100 of 162 checked); arXiv's default licence does not
  allow sharing. Some CC licences are non-commercial. PyMuPDF is AGPL-licensed, which matters for a
  closed-source product.
- **One judge.** Gemini grades every answer; it was checked against my labels in an earlier lab, and its
  leniency on refusals was found and fixed here, but it is still one model's opinion.
- **No container or live demo.** The app needs a GPU for comfortable speed, and hosting it with an API key
  needs care; arXiv also rate-limits the live search tool (it answers HTTP 429 when busy).

**Next steps**
- A larger test set with multi-paper questions, and a second judge to compare with.
- A check in code that the agent opened a paper before answering about it.
- Entity matching for near-miss questions (GPT-4 vs GPT-4o) before answering.
- A layout-aware PDF parser for two-column papers and tables.
- A Dockerfile (CPU image plus an Ollama service) and a hosted demo with the Gemini model.
