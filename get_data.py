"""Download about 100 open-licence arXiv papers about RAG, LLM agents and LLM evaluation into data/ (not in git).

1. Search the arXiv API with a few topic queries (most relevant first).
2. Look up each paper's licence (arXiv's OAI-PMH service) and keep only Creative Commons ones:
   most papers use arXiv's default licence, which allows arXiv to share them but not us.
3. Download the PDFs.

arXiv asks automated clients for at most one request every 3 seconds, so this takes about 30 minutes.
It can be stopped and started again: finished steps are saved and skipped.

Run it with:  uv run python get_data.py
"""

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

LAB = Path(__file__).resolve().parent
DATA = LAB / "data"
PDFS = DATA / "pdfs"
HEADERS = {"User-Agent": "paper-assistant/1.0 (educational project)"}
GAP_SECONDS = 3.1  # arXiv's limit for automated clients
TARGET = 100  # papers to keep
SINCE = "2023"  # only papers first published in 2023 or later

# (query in the arXiv search syntax, how many results to check, how many papers to keep from it)
QUERIES = [
    ('abs:"retrieval-augmented generation"', 300, 50),
    ('abs:"LLM agents" AND abs:"tool"', 150, 25),
    ('abs:"hallucination" AND abs:"large language models" AND abs:"evaluation"', 150, 25),
]
ATOM = {"a": "http://www.w3.org/2005/Atom"}
_last_request = 0.0


def get(url, tries=5):
    """Download a URL, waiting between requests and retrying on errors."""
    global _last_request
    for attempt in range(tries):
        time.sleep(max(0.0, _last_request + GAP_SECONDS - time.monotonic()))
        _last_request = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as reply:
                return reply.read()
        except OSError as error:  # network errors and HTTP errors (urllib's errors are OSErrors)
            if attempt == tries - 1:
                raise
            print(f"  retry after error: {error}", flush=True)
            time.sleep(60 * (attempt + 1))  # arXiv's rate limit (429) needs a long pause
    raise RuntimeError("unreachable")


def search(query, count):
    """Metadata of the `count` most relevant papers for a query, 100 per request."""
    papers = []
    for start in range(0, count, 100):
        params = {"search_query": query, "start": start, "max_results": min(100, count - start),
                  "sortBy": "relevance"}  # fmt: skip
        root = ET.fromstring(get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)))
        for entry in root.findall("a:entry", ATOM):
            arxiv_id = re.sub(r"v\d+$", "", entry.find("a:id", ATOM).text.rsplit("/abs/", 1)[1])
            papers.append({
                "id": arxiv_id,
                "title": " ".join(entry.find("a:title", ATOM).text.split()),
                "abstract": " ".join(entry.find("a:summary", ATOM).text.split()),
                "authors": [a.find("a:name", ATOM).text for a in entry.findall("a:author", ATOM)],
                "published": entry.find("a:published", ATOM).text[:10],
                "query": query,
            })  # fmt: skip
    return papers


def licence(arxiv_id):
    """The paper's licence URL (empty if none is given)."""
    url = f"https://export.arxiv.org/oai2?verb=GetRecord&identifier=oai:arXiv.org:{arxiv_id}&metadataPrefix=arXiv"
    found = re.search(rb"<license>([^<]*)</license>", get(url))
    return found.group(1).decode() if found else ""


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def save(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    PDFS.mkdir(parents=True, exist_ok=True)

    # 1. candidates from the searches (saved, so a restart doesn't search again)
    candidates_path = DATA / "candidates.jsonl"
    candidates = load(candidates_path)
    for query, count, _ in QUERIES:
        if not any(c["query"] == query for c in candidates):
            print(f"searching: {query}", flush=True)
            candidates += search(query, count)
            save(candidates_path, candidates)  # after each query, so a restart doesn't search again

    # 2. licences, checked in relevance order until each query has enough open papers
    licences_path = DATA / "licences.json"
    licences = json.loads(licences_path.read_text()) if licences_path.exists() else {}
    chosen, seen = [], set()
    for query, _, keep in QUERIES:
        kept = 0
        for paper in (c for c in candidates if c["query"] == query):
            if kept == keep or len(chosen) == TARGET:
                break
            if paper["id"] in seen or paper["published"] < SINCE:
                continue
            seen.add(paper["id"])
            if paper["id"] not in licences:
                licences[paper["id"]] = licence(paper["id"])
                licences_path.write_text(json.dumps(licences, indent=0))
            if "creativecommons.org" in licences[paper["id"]]:
                chosen.append(paper | {"licence": licences[paper["id"]]})
                kept += 1
        print(f"{query}: kept {kept} of the papers checked so far ({len(licences)} licences looked up)")

    # 3. the PDFs
    for number, paper in enumerate(chosen, 1):
        path = PDFS / f"{paper['id']}.pdf"
        if not path.exists():
            path.write_bytes(get(f"https://arxiv.org/pdf/{paper['id']}"))
            print(f"{number}/{len(chosen)} {paper['id']} {paper['title'][:60]}")
    save(DATA / "papers.jsonl", chosen)
    print(f"{len(chosen)} papers in data/papers.jsonl, PDFs in data/pdfs/")


if __name__ == "__main__":
    main()
