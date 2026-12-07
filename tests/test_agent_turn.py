"""Layer 2: the code around the LLM call, with the agent replaced by a stub (canned messages)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import agent


class StubAgent:
    """Stands in for the compiled LangGraph agent: returns fixed messages, or raises."""

    def __init__(self, messages=None, error=None):
        self.messages = messages or []
        self.error = error
        self.inputs = []

    def invoke(self, agent_input):
        self.inputs.append(agent_input)
        if self.error:
            raise self.error
        return {"messages": [*agent_input["messages"], *self.messages]}


@pytest.fixture
def use_stub(monkeypatch):
    def install(stub: StubAgent) -> StubAgent:
        monkeypatch.setattr(agent, "_get_agent", lambda: stub)
        return stub

    return install


def tool_call(name: str, call_id: str = "call-1", **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


# ---------------------------------------------------------------------------
# agent_chat_turn
# ---------------------------------------------------------------------------


def test_chat_turn_returns_final_reply_and_updates_history(use_stub):
    stub = use_stub(StubAgent([AIMessage(content="What tstop do you want?")]))
    history = [AIMessage(content="Hi!")]

    reply, config = agent.agent_chat_turn(history, "Let's start")

    assert reply == "What tstop do you want?"
    assert config is None
    assert [m.content for m in history] == ["Hi!", "Let's start", "What tstop do you want?"]
    # The agent saw the earlier history plus the new message
    assert [m.content for m in stub.inputs[0]["messages"]] == ["Hi!", "Let's start"]


def test_chat_turn_skips_tool_call_messages(use_stub):
    use_stub(StubAgent([tool_call("get_report_types"), AIMessage(content="Which report type?")]))
    reply, _ = agent.agent_chat_turn([], "I want a report")
    assert reply == "Which report type?"


def test_chat_turn_joins_gemini_content_blocks(use_stub):
    blocks = [
        {"type": "text", "text": "Hello "},
        {"type": "thinking", "thinking": "hidden"},
        "there",
    ]
    use_stub(StubAgent([AIMessage(content=blocks)]))
    reply, _ = agent.agent_chat_turn([], "hi")
    assert reply == "Hello there"


def test_chat_turn_returns_config_when_reply_contains_valid_json(use_stub, valid_config_reply):
    use_stub(StubAgent([AIMessage(content=valid_config_reply)]))
    _, config = agent.agent_chat_turn([], "generate it")
    assert config is not None
    assert config.run.tstop == 100.0


@pytest.mark.parametrize(
    "reply",
    [
        "```json\n{not valid json\n```",
        '```json\n{"run": {"tstop": 100}}\n```',  # parses, but dt and random_seed are missing
    ],
)
def test_chat_turn_ignores_invalid_config(use_stub, reply):
    use_stub(StubAgent([AIMessage(content=reply)]))
    reply_text, config = agent.agent_chat_turn([], "generate it")
    assert reply_text == reply
    assert config is None


def test_chat_turn_handles_llm_errors_without_leaking_them(use_stub, caplog):
    use_stub(StubAgent(error=RuntimeError("429 RESOURCE_EXHAUSTED key=secret-ish")))
    history = []

    reply, config = agent.agent_chat_turn(history, "hi")

    assert reply == "Sorry, something went wrong while generating a reply. Please try again."
    assert "429" not in reply  # the details go to the log, not to the user
    assert "429 RESOURCE_EXHAUSTED" in caplog.text
    assert config is None
    assert isinstance(history[0], HumanMessage)
    assert len(history) == 2


def test_chat_turn_without_final_message(use_stub):
    use_stub(StubAgent([tool_call("get_report_types")]))
    reply, _ = agent.agent_chat_turn([], "hi")
    assert reply == "No response generated."


# ---------------------------------------------------------------------------
# agent_opening_message
# ---------------------------------------------------------------------------


def test_opening_message(use_stub):
    use_stub(StubAgent([AIMessage(content="Hello! What tstop?")]))
    assert agent.agent_opening_message() == "Hello! What tstop?"


def test_opening_message_without_final_message_uses_fallback(use_stub):
    # Only a tool call, no final reply: don't return the tool call's empty content as the greeting
    use_stub(StubAgent([tool_call("get_input_modules")]))
    assert agent.agent_opening_message() == "Hello! Let's build a SONATA config."


def test_opening_message_falls_back_on_error(use_stub):
    use_stub(StubAgent(error=RuntimeError("boom")))
    assert agent.agent_opening_message() == "Hello! I'm ready to help you build a SONATA config."


# ---------------------------------------------------------------------------
# agent_extract_config
# ---------------------------------------------------------------------------


def test_extract_config_success(use_stub, valid_config_reply):
    stub = use_stub(StubAgent([AIMessage(content=valid_config_reply)]))
    config, error = agent.agent_extract_config([AIMessage(content="Hi")])
    assert error is None
    assert config.run.random_seed == 1
    # It asks the agent to generate and validate the config
    assert "validate_config" in stub.inputs[0]["messages"][-1].content


def test_extract_config_without_json_block(use_stub):
    use_stub(StubAgent([AIMessage(content="I need more information first.")]))
    config, error = agent.agent_extract_config([])
    assert config is None
    assert error == "Agent did not produce a JSON config block."


def test_extract_config_with_invalid_config(use_stub):
    use_stub(StubAgent([AIMessage(content='```json\n{"run": {}}\n```')]))
    config, error = agent.agent_extract_config([])
    assert config is None
    assert "tstop" in error


def test_extract_config_with_no_reply(use_stub):
    use_stub(StubAgent([tool_call("validate_config", config_json="{}")]))
    assert agent.agent_extract_config([]) == (None, "Agent produced no response.")


def test_extract_config_handles_llm_errors(use_stub):
    use_stub(StubAgent(error=RuntimeError("timeout")))
    config, error = agent.agent_extract_config([])
    assert config is None
    assert error == "Could not generate the config. Please try again."
