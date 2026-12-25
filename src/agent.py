"""The research agent: a hand-written loop where the model calls the paper tools until it can answer.

    task -> model -> asks for tool(s)? -- yes --> check + run them -> results go back to the model -> repeat
                                       -- no  --> that text is the final answer

It handles requests a single search can't: "summarise paper X", "compare how papers A and B evaluate
faithfulness", "is there a newer paper on Y?". Guardrails: a step limit, a check of the task and of every
tool's arguments, a stop when the model repeats the same call, and, if a guardrail stops the agent, one
last model call without tools so the user still gets an answer from what was found. A model that
answers before using any tool ("there is no such paper", without looking) is sent back once to search.
"""

import os
import re
import time
from dataclasses import dataclass, field

import ollama
from google import genai
from google.genai import types

from src.tools import TOOLS, run_tool

LOCAL = "qwen3:4b-instruct"
GEMINI = "gemini-3.1-flash-lite"
MAX_STEPS = 8  # model calls per task; a stuck agent stops here instead of looping forever
MAX_TASK_CHARS = 1000

SYSTEM = """You are a research assistant for a collection of research papers about retrieval-augmented
generation (RAG), LLM agents and LLM evaluation. You have tools to search the papers, list them, read
a section and search arXiv.
- Answer only from what the tools return. Never state a fact about a paper that you did not read in a tool result.
- Cite every fact with the arXiv id and page, like (2312.10997, p. 4).
- For a summary, read the abstract (paper_info) and the conclusion (read_section) first.
- You can call several tools one after another. When you have enough, reply with a short answer.
- If the tools don't give the answer, say so plainly."""
NUDGE = "You have not used any tool yet. Search the paper collection with a tool before you answer."
FINAL = "Stop using tools now. Answer the task from the tool results above, or say what you could not find."


@dataclass
class Step:
    tool: str
    arguments: dict
    result: str


@dataclass
class Run:
    """Everything that happened while the agent worked on one task."""

    task: str
    model: str
    answer: str = ""
    steps: list[Step] = field(default_factory=list)
    model_calls: int = 0
    stopped: str = "answered"  # answered, step limit, repeated call, or rejected task
    seconds: float = 0.0
    nudged: bool = False  # True once the agent was told to search before answering


def check_task(task):
    """Input check before the agent starts. Returns a reason to refuse, or None."""
    if not task.strip():
        return "The task is empty."
    if len(task) > MAX_TASK_CHARS:
        return f"The task is longer than {MAX_TASK_CHARS} characters."
    return None


def repeated(run, name, arguments):
    """True if the agent already made this exact call twice."""
    return sum(s.tool == name and s.arguments == arguments for s in run.steps) >= 2


def act(run, name, arguments):
    """Run one tool call and record it."""
    result = run_tool(name, arguments)
    run.steps.append(Step(name, arguments, result))
    return result


# ---- local model (Ollama) ----------------------------------------------------------------------


def run_local(task, max_steps=MAX_STEPS, on_step=None):
    """The loop with the local model. on_step(step) is called after every tool call (for the web page)."""
    run, started = Run(task, LOCAL), time.perf_counter()
    if reason := check_task(task):
        run.answer, run.stopped = f"Refused: {reason}", "rejected task"
        return run
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    tools = [{"type": "function", "function": t.schema()} for t in TOOLS.values()]
    options = {"temperature": 0, "num_ctx": 12288}
    for _ in range(max_steps):
        reply = ollama.chat(model=LOCAL, messages=messages, tools=tools, options=options)
        run.model_calls += 1
        message = reply["message"]
        messages.append(message)
        if not message.get("tool_calls"):
            if not run.steps and not run.nudged:  # answered without looking: send it back once
                run.nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue
            run.answer = message.get("content", "").strip()
            break
        for call in message["tool_calls"]:
            name, arguments = call["function"]["name"], dict(call["function"]["arguments"])
            if repeated(run, name, arguments):  # every call still gets a result, as the API expects
                run.stopped, result = "repeated call", "Stopped: this exact call was already made twice."
            else:
                result = act(run, name, arguments)
                if on_step:
                    on_step(run.steps[-1])
            messages.append({"role": "tool", "content": result, "tool_name": name})
        if run.stopped != "answered":
            break
    else:
        run.stopped = "step limit"
    if run.stopped != "answered":  # a guardrail stopped it: one last call without tools
        reply = ollama.chat(
            model=LOCAL, messages=[*messages, {"role": "user", "content": FINAL}], options=options
        )
        run.model_calls += 1
        run.answer = reply["message"]["content"].strip()
    run.seconds = time.perf_counter() - started
    return run


# ---- API model (Gemini) ------------------------------------------------------------------------

_client = None
_last_call = 0.0
GAP_SECONDS = float(os.environ.get("GEMINI_MIN_GAP_SECONDS", "4.2"))  # free tier: 15 calls a minute


def gemini_call(contents, config, tries=6):
    """One Gemini request, paced for the free tier, retrying rate limits, server errors and timeouts."""
    global _client, _last_call
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options={"timeout": 60_000})
    for attempt in range(tries):
        time.sleep(max(0.0, _last_call + GAP_SECONDS - time.monotonic()))
        _last_call = time.monotonic()
        try:
            return _client.models.generate_content(model=GEMINI, contents=contents, config=config)
        except Exception as error:  # only temporary errors are retried
            code = getattr(error, "code", None)
            if (
                not (code in {429, 500, 503, 504} or "time" in type(error).__name__.lower())
                or attempt == tries - 1
            ):
                raise
            hint = re.search(r"retry in ([\d.]+)s", str(error), re.IGNORECASE)
            time.sleep(float(hint.group(1)) + 1 if hint else 2 ** (attempt + 2))
    raise RuntimeError("unreachable")


def run_gemini(task, max_steps=MAX_STEPS, on_step=None):
    """The same loop with Gemini's function calling."""
    run, started = Run(task, GEMINI), time.perf_counter()
    if reason := check_task(task):
        run.answer, run.stopped = f"Refused: {reason}", "rejected task"
        return run
    declarations = [
        types.FunctionDeclaration(
            name=t.name, description=t.description, parameters_json_schema=t.schema()["parameters"]
        )
        for t in TOOLS.values()
    ]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0,
        tools=[types.Tool(function_declarations=declarations)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run the tools
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]
    for _ in range(max_steps):
        reply = gemini_call(contents, config)
        run.model_calls += 1
        calls = reply.function_calls or []
        if not calls:
            if not run.steps and not run.nudged:  # answered without looking: send it back once
                run.nudged = True
                contents.append(reply.candidates[0].content)
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=NUDGE)]))
                continue
            run.answer = (reply.text or "").strip()
            break
        contents.append(reply.candidates[0].content)
        parts = []
        for call in calls:
            arguments = dict(call.args or {})
            if repeated(run, call.name, arguments):  # every call still gets a result, as the API expects
                run.stopped, result = "repeated call", "Stopped: this exact call was already made twice."
            else:
                result = act(run, call.name, arguments)
                if on_step:
                    on_step(run.steps[-1])
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))
        if run.stopped != "answered":
            break
    else:
        run.stopped = "step limit"
    if run.stopped != "answered":  # one last call without tools, so the user still gets an answer
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=FINAL)]))
        no_tools = config.model_copy(update={"tools": None, "automatic_function_calling": None})
        run.answer = (gemini_call(contents, no_tools).text or "").strip()
        run.model_calls += 1
    run.seconds = time.perf_counter() - started
    return run


AGENTS = {"local": run_local, "gemini": run_gemini}
