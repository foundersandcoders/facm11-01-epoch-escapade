import pytest
from fakes import FakeClient, reply, text, tool_use

from metadata_assistant.agent import AgentError, run_agent
from metadata_assistant.config import AgentConfig
from metadata_assistant.tools import Tool, ToolRegistry


def make_registry(func=lambda value: f"echo {value}") -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="echo",
            description="Echo a value.",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
            func=func,
        )
    )
    return registry


def run(client, registry=None, **kwargs):
    events = []
    result = run_agent(
        client, "hello", registry or make_registry(), on_event=events.append, **kwargs
    )
    return result, events


def last_tool_result(client: FakeClient) -> dict:
    """The tool_result block the loop sent back in its most recent request."""
    return client.requests[-1]["messages"][-1]["content"][0]


def test_returns_text_when_model_ends_turn():
    client = FakeClient([reply(text("All done."))])

    result, _ = run(client)

    assert result.text == "All done."
    assert result.stop_reason == "end_turn"
    assert result.turns == 1


def test_request_carries_config_tools_and_system_prompt():
    client = FakeClient([reply(text("ok"))])
    config = AgentConfig(model="some-model", max_tokens=123, max_turns=3)

    run(client, config=config, system="Be careful.")

    request = client.requests[0]
    assert request["model"] == "some-model"
    assert request["max_tokens"] == 123
    assert request["system"] == "Be careful."
    assert [t["name"] for t in request["tools"]] == ["echo"]
    assert request["messages"] == [{"role": "user", "content": "hello"}]


def test_system_prompt_is_omitted_when_not_given():
    client = FakeClient([reply(text("ok"))])

    run(client)

    assert "system" not in client.requests[0]


def test_runs_tool_and_sends_result_back():
    client = FakeClient(
        [
            reply(tool_use("echo", {"value": "hi"}, call_id="abc"), stop_reason="tool_use"),
            reply(text("The tool said: echo hi")),
        ]
    )

    result, events = run(client)

    assert result.turns == 2
    assert last_tool_result(client) == {
        "type": "tool_result",
        "tool_use_id": "abc",
        "content": "echo hi",
        "is_error": False,
    }
    assert [e["type"] for e in events if e["type"].startswith("tool")] == [
        "tool_call",
        "tool_result",
    ]


def test_all_tool_results_of_one_turn_go_back_in_one_message():
    client = FakeClient(
        [
            reply(
                tool_use("echo", {"value": "a"}, call_id="1"),
                tool_use("echo", {"value": "b"}, call_id="2"),
                stop_reason="tool_use",
            ),
            reply(text("done")),
        ]
    )

    run(client)

    messages = client.requests[-1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [r["tool_use_id"] for r in messages[-1]["content"]] == ["1", "2"]


def test_unknown_tool_is_reported_as_error_and_loop_continues():
    client = FakeClient(
        [
            reply(tool_use("run_shell", {"command": "ls"}), stop_reason="tool_use"),
            reply(text("Sorry, I cannot do that.")),
        ]
    )

    result, _ = run(client)

    assert last_tool_result(client)["is_error"] is True
    assert "Unknown tool 'run_shell'" in last_tool_result(client)["content"]
    assert result.text == "Sorry, I cannot do that."


def test_tool_exception_is_reported_as_error_and_loop_continues():
    def broken(value):
        raise ValueError("boom")

    client = FakeClient(
        [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use"), reply(text("ok"))]
    )

    run(client, registry=make_registry(broken))

    assert last_tool_result(client)["is_error"] is True
    assert last_tool_result(client)["content"] == "ValueError: boom"


def test_successful_result_starting_with_the_word_error_is_not_an_error():
    # The first skeleton decided this by checking whether the text started with "Error:".
    client = FakeClient(
        [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use"), reply(text("ok"))]
    )

    run(client, registry=make_registry(lambda value: "Error: rates in railway signalling"))

    assert last_tool_result(client)["is_error"] is False


def test_reply_cut_off_at_max_tokens_raises_and_runs_no_tool():
    calls = []
    client = FakeClient([reply(tool_use("echo", {"value": "x"}), stop_reason="max_tokens")])

    with pytest.raises(AgentError, match="cut off at max_tokens") as raised:
        run(client, registry=make_registry(lambda value: calls.append(value) or "ran"))

    assert raised.value.stop_reason == "max_tokens"
    assert calls == []


def test_unhandled_stop_reason_raises_with_the_reason():
    client = FakeClient([reply(text("..."), stop_reason="refusal")])

    with pytest.raises(AgentError, match="unhandled reason: refusal") as raised:
        run(client)

    assert raised.value.stop_reason == "refusal"


def test_stops_after_max_turns():
    looping = [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use") for _ in range(3)]
    client = FakeClient(looping)

    with pytest.raises(AgentError, match="did not finish within 3 turns"):
        run(client, config=AgentConfig(max_turns=3))

    assert len(client.requests) == 3
