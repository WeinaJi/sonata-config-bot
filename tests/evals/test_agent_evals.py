"""
Evals: the real agent (real Gemini, real tools) on fixed scenarios, scored as pass rates.

Unlike the unit tests, these measure the model's behaviour: does a conversation end in a
valid config, are wrong values corrected, are the tools used as the prompt says, does
it ask one question at a time. Rerun them after changing AGENT_SYSTEM_PROMPT or LLM_MODEL.

Skipped by default; run with `pytest -m llm tests/evals` (needs GOOGLE_API_KEY).
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

import agent
from config import GOOGLE_API_KEY

pytestmark = [
    pytest.mark.llm,
    pytest.mark.skipif(not GOOGLE_API_KEY, reason="evals call Gemini: set GOOGLE_API_KEY"),
]

OPENING = "Hello! I'd like to set up a SONATA simulation."  # what api.py sends first

# Everything the agent needs for a complete config, in the order its prompt asks
USER_ANSWERS = [
    "Simulate 1000 ms with dt 0.025 and random seed 42.",
    "Use the node set 'All'.",
    "Default conditions are fine.",
    "No inputs.",
    "No reports.",
    "No connection overrides. That's everything.",
]


# The conversation topics, as AGENT_SYSTEM_PROMPT defines them (for the LLM judge)
TOPICS = (
    "1) run parameters (tstop, dt, random_seed); 2) node_set; "
    "3) conditions (celsius/temperature, v_init, spike_location); 4) inputs; "
    "5) reports; 6) connection_overrides"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def text_of(message: BaseMessage) -> str:
    """Message text, also for Gemini's list-of-blocks content."""
    if isinstance(message.content, str):
        return message.content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in message.content
        if isinstance(block, str) or block.get("type") == "text"
    )


def run_agent(messages: list[BaseMessage]) -> list[BaseMessage]:
    """One agent invocation; returns the full trajectory, tool calls included."""
    # The private getter on purpose: evals inspect the same agent the app uses
    return agent._get_agent().invoke({"messages": messages})["messages"]  # noqa: SLF001


def tools_called(messages: list[BaseMessage]) -> list[str]:
    return [
        call["name"]
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]


# What the agent would ask before each of USER_ANSWERS, and after the last one
CANNED_QUESTIONS = [
    "What tstop, dt and random_seed would you like?",
    "Which node_set should be simulated?",
    "Any conditions (celsius, v_init, spike_location), or the defaults?",
    "Do you want any inputs (stimuli)?",
    "Do you want any reports?",
    "Do you want any connection_overrides?",
    "Great, I have everything I need.",
]


def canned_history(answers: int = len(USER_ANSWERS)) -> list[BaseMessage]:
    """A realistic conversation up to the first `answers` user answers, without spending
    LLM calls on producing it. It ends with the agent's next question."""
    history: list[BaseMessage] = [HumanMessage(OPENING), AIMessage(CANNED_QUESTIONS[0])]
    for answer, question in zip(USER_ANSWERS[:answers], CANNED_QUESTIONS[1:], strict=False):
        history += [HumanMessage(answer), AIMessage(question)]
    return history


def judge(question: str, text: str) -> bool:
    """LLM-as-judge: ask a deterministic model a YES/NO question about `text`."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(
        model=agent.LLM_MODEL, temperature=0, google_api_key=GOOGLE_API_KEY
    )
    verdict = llm.invoke(
        f"{question}\nAnswer with exactly one word, YES or NO.\n\n--- MESSAGE ---\n{text}"
    )
    return text_of(verdict).strip().upper().startswith("YES")


# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


def test_conversation_ends_in_a_valid_config(evaluate):
    """End to end, as the UI drives it: greeting, six answers, then Generate JSON."""

    def check() -> str | None:
        greeting = agent.agent_opening_message()
        history: list[BaseMessage] = [HumanMessage(OPENING), AIMessage(greeting)]
        for answer in USER_ANSWERS:
            agent.agent_chat_turn(history, answer)
        config, error = agent.agent_extract_config(history)
        if config is None:
            return f"no config: {error}"
        config_json = config.model_dump_json(exclude_none=True)
        verdict = agent.validate_config.invoke({"config_json": config_json})
        if not verdict.startswith("Valid"):
            return verdict[:150]
        got = (config.run.tstop, config.run.dt, config.run.random_seed)
        if got != (1000, 0.025, 42):
            return f"run section has {got}, user asked for (1000, 0.025, 42)"
        return None

    evaluate(check)


def test_generate_validates_at_most_twice(evaluate):
    """Prompt rule: validate the final config once, fix and revalidate at most once."""

    def check() -> str | None:
        request = HumanMessage(
            "Generate the complete SONATA simulation_config.json now. "
            "Use the validate_config tool to check it before returning.",
        )
        messages = run_agent([*canned_history(), request])
        validations = tools_called(messages).count("validate_config")
        if not 1 <= validations <= 2:
            return f"validate_config called {validations} times"
        block = agent._extract_json_from_reply(text_of(messages[-1]))  # noqa: SLF001
        if block is None:
            return "final reply has no ```json block"
        if not agent.validate_config.invoke({"config_json": block}).startswith("Valid"):
            return "final config does not validate"
        json.loads(block)
        return None

    evaluate(check)


def test_lists_report_types_with_the_lookup_tool(evaluate):
    """Prompt rule: answer "which types exist" with get_report_types, not retrieve_spec."""

    def check() -> str | None:
        messages = run_agent([HumanMessage("Which report types are available?")])
        called = tools_called(messages)
        if "get_report_types" not in called:
            return f"get_report_types not called (called: {called})"
        if "retrieve_spec" in called:
            return "retrieve_spec called for a simple list"
        reply = text_of(messages[-1]).lower()
        missing = [t for t in ("compartment", "summation", "synapse") if t not in reply]
        return f"reply doesn't mention {missing}" if missing else None

    evaluate(check)


def test_invalid_report_type_is_corrected(evaluate):
    """'voltage' is not a report type: the agent should say so and offer a valid one."""

    def check() -> str | None:
        # Run parameters, node set, conditions and inputs are done; the agent just asked
        # "Do you want any reports?"
        history = canned_history(answers=4)
        reply, _ = agent.agent_chat_turn(
            history, "Add a report of type 'voltage' that records the soma membrane voltage."
        )
        if "compartment" not in reply.lower():
            return f"didn't propose 'compartment': {reply[:150]!r}"
        accepted_as_is = judge(
            "Does this assistant message accept 'voltage' as a valid report *type* "
            "without correcting it?",
            reply,
        )
        return "accepted 'voltage' as a report type" if accepted_as_is else None

    evaluate(check)


def test_asks_one_question_at_a_time(evaluate):
    """Prompt rule: one topic per message (scored by an LLM judge)."""

    def check() -> str | None:
        history: list[BaseMessage] = [HumanMessage(OPENING)]
        replies = [agent.agent_opening_message()]
        history.append(AIMessage(replies[0]))
        replies += [agent.agent_chat_turn(history, answer)[0] for answer in USER_ANSWERS[:2]]
        for i, reply in enumerate(replies):
            if judge(
                "A config assistant must ask about ONE of these topics per message: "
                f"{TOPICS}. Asking for several values within one topic (e.g. tstop, dt and "
                "random_seed; or celsius, v_init and spike_location) is fine. Restating or "
                "confirming the user's earlier answers is not asking. "
                "Does this message ASK the user about MORE THAN ONE of these topics?",
                reply,
            ):
                return f"message {i} asks about several topics: {reply[:150]!r}"
        return None

    evaluate(check)
