"""Layer 1: the agent's tools and helpers are plain functions — test them directly."""

import json

import libsonata
import pytest

import agent
from agent import (
    _extract_json_from_reply,
    get_connection_override_fields,
    get_input_modules,
    get_report_types,
    retrieve_spec,
    validate_config,
)

# ---------------------------------------------------------------------------
# validate_config
# ---------------------------------------------------------------------------


def test_validate_config_accepts_valid_config(valid_config_json):
    assert validate_config.invoke({"config_json": valid_config_json}).startswith("Valid")


def test_validate_config_reports_json_errors():
    assert validate_config.invoke({"config_json": "{not json"}).startswith("JSON parse error")


def test_validate_config_reports_missing_required_section():
    result = validate_config.invoke({"config_json": "{}"})
    assert result.startswith("Schema validation failed")
    assert "run" in result


def test_validate_config_reports_wrong_enum_value():
    config = {"run": {"tstop": 100, "dt": 0.025, "random_seed": 1, "integration_method": "rk4"}}
    result = validate_config.invoke({"config_json": json.dumps(config)})
    assert result.startswith("Schema validation failed")
    assert "integration_method" in result


def test_validate_config_reports_libsonata_errors(monkeypatch, valid_config_json):
    def reject(*_args):
        raise libsonata.SonataError("bad simulation config")

    monkeypatch.setattr(agent.libsonata, "SimulationConfig", reject)
    result = validate_config.invoke({"config_json": valid_config_json})
    assert result == "libsonata validation failed: bad simulation config"


# ---------------------------------------------------------------------------
# Lookup tools
# ---------------------------------------------------------------------------


def test_get_input_modules_lists_libsonata_modules():
    modules = json.loads(get_input_modules.invoke({}))
    assert {"linear", "pulse", "noise"} <= set(modules)


def test_get_report_types_lists_libsonata_types():
    types = json.loads(get_report_types.invoke({}))
    assert {"compartment", "summation", "synapse"} <= set(types)


def test_get_connection_override_fields_splits_required_and_optional():
    result = json.loads(get_connection_override_fields.invoke({}))
    assert set(result["required_fields"]) == {"name", "source", "target"}
    assert "weight" in result["optional_fields"]
    assert not set(result["required_fields"]) & set(result["optional_fields"])


def test_retrieve_spec_delegates_to_rag(monkeypatch):
    import rag

    calls = []
    monkeypatch.setattr(rag, "retrieve", lambda query: calls.append(query) or "spec text")
    assert retrieve_spec.invoke({"query": "report dt"}) == "spec text"
    assert calls == ["report dt"]


def test_tools_have_descriptions_for_the_llm():
    # The LLM picks tools by their docstrings; an empty one makes a tool invisible in practice
    for tool in agent.TOOLS:
        assert tool.description.strip(), tool.name


# ---------------------------------------------------------------------------
# _extract_json_from_reply
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('Here:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```json {"a": 1} ```', '{"a": 1}'),
        ('first\n```json\n{"a": 1}\n```\nsecond\n```json\n{"b": 2}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', None),  # only ```json blocks count
        ("no code block at all", None),
    ],
)
def test_extract_json_from_reply(reply, expected):
    assert _extract_json_from_reply(reply) == expected
