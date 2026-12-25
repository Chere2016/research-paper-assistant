"""Tests for the tools and the agent loop. Fast: fake papers and a fake model, no data, GPU or network."""

import pytest

from src import agent, tools

PAPERS = {
    "2309.15217": {"id": "2309.15217", "title": "Ragas: Automated Evaluation of Retrieval Augmented Generation",
                   "abstract": "A framework for reference-free evaluation of RAG pipelines.",
                   "authors": ["A. One", "B. Two"], "published": "2023-09-26"},
    "2401.00001": {"id": "2401.00001", "title": "A Study of Tool Use in LLM Agents",
                   "abstract": "We test agents that call tools.", "authors": ["C. Three"], "published": "2024-01-01"},
}  # fmt: skip
SECTIONS = {
    "2309.15217": [
        {"paper": "2309.15217", "section": "1 Introduction", "page": 1, "text": "RAG needs evaluation."},
        {"paper": "2309.15217", "section": "6 Conclusion", "page": 7, "text": "Ragas works without labels."},
    ]
}


@pytest.fixture(autouse=True)
def fake_collection(monkeypatch):
    """Every test sees the two fake papers instead of reading data/ from disk."""
    monkeypatch.setattr(tools, "papers", lambda: PAPERS)
    monkeypatch.setattr(tools, "sections", lambda: SECTIONS)


def test_find_papers_ranks_title_matches_first():
    found = tools.find_papers("evaluation of retrieval augmented generation").splitlines()
    assert found[0].startswith("2309.15217")
    assert tools.find_papers("of the a") == "No paper matches."  # stopwords alone match nothing


def test_read_section_by_number_or_name():
    assert "without labels" in tools.read_section("2309.15217", "6")
    assert "without labels" in tools.read_section("2309.15217", "conclusion")
    assert tools.read_section("2309.15217", "Results").startswith("Error: no section")  # lists the real ones


def test_run_tool_turns_bad_input_into_messages():
    assert "no tool called" in tools.run_tool("delete_papers", {})
    assert tools.run_tool("paper_info", {"paper": "ragas"}).startswith("Error: ValidationError")  # bad id
    assert "not in the collection" in tools.run_tool("paper_info", {"paper": "9999.99999"})
    assert "Abstract: A framework" in tools.run_tool("paper_info", {"paper": "2309.15217"})


class FakeOllama:
    """Plays a fixed list of model replies, one per call, and keeps the messages it was sent."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, model, messages, tools=None, options=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return {"message": self.replies.pop(0)}


def tool_call(name, **arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def test_agent_calls_tools_then_answers(monkeypatch):
    fake = FakeOllama([
        tool_call("paper_info", paper="2309.15217"),
        tool_call("read_section", paper="2309.15217", section="Conclusion"),
        {"role": "assistant", "content": "Ragas evaluates RAG without labels (2309.15217, p. 7)."},
    ])  # fmt: skip
    monkeypatch.setattr(agent.ollama, "chat", fake.chat)
    seen = []
    run = agent.run_local("Summarise the Ragas paper.", on_step=seen.append)
    assert run.stopped == "answered" and run.model_calls == 3
    assert [s.tool for s in run.steps] == ["paper_info", "read_section"] == [s.tool for s in seen]
    assert (
        "without labels" in fake.calls[2]["messages"][-1]["content"]
    )  # the tool result went back to the model
    assert run.answer.endswith("(2309.15217, p. 7).")


def test_agent_stops_a_repeated_call_and_still_answers(monkeypatch):
    same = tool_call("find_papers", query="ragas")
    fake = FakeOllama([same, same, same, {"role": "assistant", "content": "Ragas is 2309.15217."}])
    monkeypatch.setattr(agent.ollama, "chat", fake.chat)
    run = agent.run_local("Which paper is Ragas?")
    assert run.stopped == "repeated call"
    assert len(run.steps) == 2  # the third identical call was not run
    assert fake.calls[-1]["tools"] is None  # the last call has no tools, so the model must answer
    assert run.answer == "Ragas is 2309.15217."


def test_agent_refuses_an_empty_task_without_calling_the_model(monkeypatch):
    monkeypatch.setattr(agent.ollama, "chat", lambda **_: pytest.fail("the model was called"))
    run = agent.run_local("   ")
    assert run.stopped == "rejected task" and run.model_calls == 0


def test_agent_that_answers_without_looking_is_sent_back_to_search(monkeypatch):
    fake = FakeOllama([
        {"role": "assistant", "content": "There is no Ragas paper in the collection."},  # did not look
        tool_call("find_papers", query="ragas"),
        {"role": "assistant", "content": "Ragas is 2309.15217."},
    ])  # fmt: skip
    monkeypatch.setattr(agent.ollama, "chat", fake.chat)
    run = agent.run_local("Summarise the Ragas paper.")
    assert run.nudged and run.model_calls == 3
    assert fake.calls[1]["messages"][-1]["content"] == agent.NUDGE  # the second call was told to search
    assert run.answer == "Ragas is 2309.15217."


def test_agent_is_sent_back_only_once(monkeypatch):
    no = {"role": "assistant", "content": "I don't know."}
    fake = FakeOllama([no, no])
    monkeypatch.setattr(agent.ollama, "chat", fake.chat)
    run = agent.run_local("Summarise the Ragas paper.")
    assert run.model_calls == 2 and run.answer == "I don't know."  # no endless loop
