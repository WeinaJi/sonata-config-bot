"""
Layer 3: the real ReAct agent (LangGraph graph, system prompt, real tools) driven by a
scripted fake LLM. Checks the wiring: model asks for a tool -> the tool runs -> its
result goes back to the model -> the model answers.
"""

import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from pydantic import Field

import agent


class ScriptedLLM(GenericFakeChatModel):
    """Returns the scripted messages in order and records what it was sent each time."""

    received: list = Field(default_factory=list)

    def bind_tools(self, _tools, **_kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted_agent(*replies: AIMessage):
    llm = ScriptedLLM(messages=iter(replies))
    return agent.build_agent(llm), llm


def tool_call(name: str, call_id: str = "call-1", **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def test_system_prompt_is_sent_to_the_model():
    graph, llm = scripted_agent(AIMessage(content="Hello!"))
    graph.invoke({"messages": [("user", "Hi")]})

    first_call = llm.received[0]
    assert isinstance(first_call[0], SystemMessage)
    assert first_call[0].content == agent.AGENT_SYSTEM_PROMPT


def test_lookup_tool_result_is_fed_back_to_the_model():
    graph, llm = scripted_agent(
        tool_call("get_report_types"),
        AIMessage(content="You can use compartment reports."),
    )

    messages = graph.invoke({"messages": [("user", "Which reports exist?")]})["messages"]

    tool_message = next(m for m in messages if isinstance(m, ToolMessage))
    assert tool_message.name == "get_report_types"
    assert "compartment" in json.loads(tool_message.content)
    # The second model call saw the tool's output
    assert any(isinstance(m, ToolMessage) for m in llm.received[1])
    assert messages[-1].content == "You can use compartment reports."


def test_validate_then_fix_loop(valid_config_json):
    graph, _ = scripted_agent(
        tool_call("validate_config", "call-1", config_json='{"run": {"tstop": 100}}'),
        tool_call("validate_config", "call-2", config_json=valid_config_json),
        AIMessage(content=f"```json\n{valid_config_json}\n```"),
    )

    messages = graph.invoke({"messages": [("user", "Generate the config")]})["messages"]

    results = [m.content for m in messages if isinstance(m, ToolMessage)]
    assert results[0].startswith("Schema validation failed")
    assert results[1].startswith("Valid")


def test_unknown_tool_is_reported_back_not_crashing():
    graph, _ = scripted_agent(tool_call("delete_everything"), AIMessage(content="Sorry."))
    messages = graph.invoke({"messages": [("user", "Hi")]})["messages"]

    tool_message = next(m for m in messages if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert messages[-1].content == "Sorry."


def test_chat_turn_end_to_end_with_scripted_model(monkeypatch, valid_config_json):
    graph, _ = scripted_agent(
        tool_call("validate_config", config_json=valid_config_json),
        AIMessage(content=f"Done:\n```json\n{valid_config_json}\n```"),
    )
    monkeypatch.setattr(agent, "_agent", graph)  # _get_agent() returns the cached agent

    reply, config = agent.agent_chat_turn([], "Use tstop=100, dt=0.025, seed 1")

    assert reply.startswith("Done:")
    assert config.run.dt == 0.025
