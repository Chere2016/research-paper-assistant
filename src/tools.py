"""The agent's tools: search the papers, list them, read one section, and search arXiv for newer papers.

Each tool is a plain Python function with a Pydantic model for its arguments. The model sees the name,
the description and the JSON schema; `run_tool` checks the arguments, runs the tool and turns any error
into text the model can read. None of these tools changes data, so none needs the user's confirmation.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache

from pydantic import BaseModel, Field

from src.papers import DATA
from src.rag import label

MAX_RESULT_CHARS = 6000  # a longer result is cut, so one tool result can't fill the model's memory


# ---- the paper collection ------------------------------------------------------------------------


@cache
def papers():
    """arXiv id -> paper metadata (title, authors, date, abstract, licence)."""
    rows = [json.loads(line) for line in (DATA / "papers.jsonl").read_text(encoding="utf-8").splitlines()]
    return {row["id"]: row for row in rows}


@cache
def sections():
    """arXiv id -> list of its sections (section name, start page, text)."""
    found = {}
    for line in (DATA / "sections.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        found.setdefault(row["paper"], []).append(row)
    return found


_retriever = None


def retriever():
    """The search index, loaded on first use (it takes about 10 seconds and 2.5 GB of GPU memory)."""
    global _retriever
    if _retriever is None:
        from src.retrieval import Retriever

        _retriever = Retriever()
    return _retriever


def close():
    if _retriever is not None:
        _retriever.close()


# ---- argument schemas --------------------------------------------------------------------------


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300, description="What to look for, in a few words.")
    paper: str | None = Field(
        default=None,
        pattern=r"^\d{4}\.\d{4,5}$",
        description="Optional arXiv id, to search inside one paper only.",
    )


class PaperArgs(BaseModel):
    paper: str = Field(pattern=r"^\d{4}\.\d{4,5}$", description="The arXiv id, e.g. 2312.10997.")


class SectionArgs(PaperArgs):
    section: str = Field(
        min_length=1, max_length=120, description="The section name, or its number like '3'."
    )


class TopicArgs(BaseModel):
    query: str = Field(
        min_length=2, max_length=200, description="Words to find papers by title and abstract."
    )


# ---- the tools -----------------------------------------------------------------------------------


def search_papers(query, paper=None):
    """The 5 most relevant passages, each with paper id, title, section and page."""
    if paper and paper not in papers():
        return f"Error: {paper} is not in the collection. Use find_papers to get ids."
    results = retriever().search(query, k=5, papers=[paper] if paper else None)
    if not results:
        return "No passage found."
    return "\n\n".join(f"[{c.paper}] ({label(c)})\n{c.text}" for c, _ in results)


def find_papers(query):
    """Papers in the collection whose title or abstract shares the most words with the query (up to 8)."""
    from src.retrieval import STOPWORDS  # here, not at the top: importing retrieval loads torch

    def words(text):
        return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS  # "of", "the"... match every paper

    wanted = words(query)
    scored = []
    for paper in papers().values():
        title, abstract = words(paper["title"]), words(paper["abstract"])
        scored.append((2 * len(wanted & title) + len(wanted & abstract), paper))  # a title word counts double
    scored = [s for s in sorted(scored, key=lambda s: -s[0]) if s[0] > 0][:8]
    if not scored:
        return "No paper matches."
    return "\n".join(f"{p['id']}: {p['title']} ({p['published'][:4]})" for _, p in scored)


def paper_info(paper):
    """Title, authors, date, abstract and the list of sections of one paper."""
    if paper not in papers():
        return f"Error: {paper} is not in the collection."
    p = papers()[paper]
    names = "; ".join(s["section"] for s in sections().get(paper, []))
    authors = ", ".join(p["authors"][:6]) + (" et al." if len(p["authors"]) > 6 else "")
    return (f"{p['title']}\narXiv {paper}, {p['published']}, by {authors}\n\nAbstract: {p['abstract']}"
            f"\n\nSections: {names}")  # fmt: skip


def read_section(paper, section):
    """The full text of one section (found by name or number) of one paper."""
    if paper not in papers():
        return f"Error: {paper} is not in the collection."
    wanted = section.lower().strip()
    for row in sections().get(paper, []):
        name = row["section"].lower()
        if name == wanted or name.startswith(wanted + " ") or wanted in name:
            return f"{row['section']} (from page {row['page']})\n{row['text']}"
    return f"Error: no section {section!r}. Sections: " + "; ".join(
        s["section"] for s in sections().get(paper, [])
    )


_last_arxiv_call = 0.0


def search_arxiv(query):
    """Live search on arXiv for papers that may not be in the collection: id, title and date of the top 5."""
    global _last_arxiv_call
    time.sleep(max(0.0, _last_arxiv_call + 3.1 - time.monotonic()))  # arXiv: one request every 3 seconds
    _last_arxiv_call = time.monotonic()
    params = {"search_query": f"all:{query}", "max_results": 5, "sortBy": "relevance"}
    request = urllib.request.Request(
        "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "paper-assistant/1.0 (educational project)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            root = ET.fromstring(reply.read())
    except urllib.error.HTTPError as error:  # 429 = arXiv asks us to slow down; 503 = arXiv is busy
        return f"arXiv is not available right now (HTTP {error.code}). Answer from the local papers instead."
    except TimeoutError:
        return "arXiv did not answer within 20 seconds. Answer from the local papers instead."
    atom = {"a": "http://www.w3.org/2005/Atom"}
    found = [
        f"{e.find('a:id', atom).text.rsplit('/abs/', 1)[1]}: {' '.join(e.find('a:title', atom).text.split())} "
        f"({e.find('a:published', atom).text[:10]})"
        for e in root.findall("a:entry", atom)
    ]
    return "\n".join(found) or "No paper found on arXiv."


@dataclass
class Tool:
    name: str
    description: str
    function: object
    args: type[BaseModel]

    def schema(self):
        """The tool as JSON schema, the format both Ollama and Gemini expect."""
        parameters = self.args.model_json_schema()
        parameters.pop("title", None)
        return {"name": self.name, "description": self.description, "parameters": parameters}


TOOLS = {
    t.name: t
    for t in [
        Tool("search_papers", "Search the passages of the paper collection. Use it for any question about "
             "the papers' content. Pass `paper` to search inside one paper.", search_papers, SearchArgs),
        Tool("find_papers", "Find papers in the collection by words in their title or abstract; returns ids.",
             find_papers, TopicArgs),
        Tool("paper_info", "Title, authors, date, abstract and section list of one paper in the collection.",
             paper_info, PaperArgs),
        Tool("read_section", "Read the full text of one section of one paper, e.g. its Conclusion.",
             read_section, SectionArgs),
        Tool("search_arxiv", "Search all of arXiv (live) for papers that may not be in the collection.",
             search_arxiv, TopicArgs),
    ]
}  # fmt: skip


def run_tool(name, arguments):
    """Check the arguments, run the tool, and return its result as text (errors too)."""
    if name not in TOOLS:
        return f"Error: there is no tool called {name!r}. Available: {', '.join(TOOLS)}."
    tool = TOOLS[name]
    try:
        checked = tool.args.model_validate(arguments)  # right fields, types, lengths and id format
        result = str(tool.function(**checked.model_dump()))
    except Exception as error:  # noqa: BLE001 - any failure becomes a message for the model, not a crash
        return f"Error: {type(error).__name__}: {str(error)[:300]}"
    return result if len(result) <= MAX_RESULT_CHARS else result[:MAX_RESULT_CHARS] + " ...(cut)"
