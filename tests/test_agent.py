import pytest
from fakes import FakeClient, reply, text, tool_use

from metadata_assistant.agent import FALLBACK_BETA, AgentError, budget_note, run_agent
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
    config = AgentConfig(model="some-model", max_tokens=123, max_turns=3, effort="low")

    run(client, config=config, system="Be careful.")

    request = client.requests[0]
    assert request["model"] == "some-model"
    assert request["max_tokens"] == 123
    assert request["system"] == [
        {"type": "text", "text": "Be careful.", "cache_control": {"type": "ephemeral"}}
    ]
    assert [t["name"] for t in request["tools"]] == ["echo"]
    assert request["messages"] == [{"role": "user", "content": "hello"}]
    assert request["output_config"] == {"effort": "low"}
    assert request["cache_control"] == {"type": "ephemeral"}
    assert "fallbacks" not in request  # some-model has no refusal fallback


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
    results = [b for b in messages[-1]["content"] if b["type"] == "tool_result"]
    assert [r["tool_use_id"] for r in results] == ["1", "2"]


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
    client = FakeClient([reply(text("..."), stop_reason="pause_turn")])

    with pytest.raises(AgentError, match="unhandled reason: pause_turn") as raised:
        run(client)

    assert raised.value.stop_reason == "pause_turn"


def test_refusal_raises_with_its_category():
    refused = reply(text(""), stop_reason="refusal")
    refused.stop_details = type("Details", (), {"category": "cyber"})()

    with pytest.raises(AgentError, match="declined the request \\(category: cyber\\)") as raised:
        run(FakeClient([refused]))

    assert raised.value.stop_reason == "refusal"


def test_stops_after_max_turns():
    looping = [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use") for _ in range(3)]
    client = FakeClient(looping)

    with pytest.raises(AgentError, match="did not finish within 3 turns"):
        run(client, config=AgentConfig(max_turns=3))

    assert len(client.requests) == 3


def terminal_registry(func=lambda value: "accepted") -> ToolRegistry:
    registry = make_registry()
    registry.register(
        Tool(
            name="finish",
            description="Finish the run.",
            input_schema={"type": "object", "properties": {"value": {"type": "string"}}},
            func=func,
            terminal=True,
        )
    )
    return registry


def test_successful_terminal_tool_ends_the_run():
    client = FakeClient(
        [reply(text("Submitting."), tool_use("finish", {"value": "x"}), stop_reason="tool_use")]
    )

    result, events = run(client, terminal_registry())

    assert len(client.requests) == 1  # no extra turn to say "done"
    assert result.ended_by == "finish"
    assert result.text == "Submitting."
    assert events[-1] == {"type": "ended_by_tool", "turn": 1, "name": "finish"}


def test_failed_terminal_tool_lets_the_agent_try_again():
    calls = []

    def finish(value):
        calls.append(value)
        if len(calls) == 1:
            raise ValueError("missing field 'title'")
        return "accepted"

    client = FakeClient(
        [
            reply(tool_use("finish", {"value": "bad"}, "c1"), stop_reason="tool_use"),
            reply(tool_use("finish", {"value": "good"}, "c2"), stop_reason="tool_use"),
        ]
    )

    result, _ = run(client, terminal_registry(finish))

    assert calls == ["bad", "good"]
    assert result.ended_by == "finish"
    assert result.turns == 2


def test_run_without_a_terminal_tool_has_no_ended_by():
    result, _ = run(FakeClient([reply(text("All done."))]))

    assert result.ended_by is None


# ---- budget, cost and fallback (#16) -------------------------------------------------------


def test_each_turn_tells_the_agent_its_budget():
    client = FakeClient(
        [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use"), reply(text("ok"))]
    )

    run(client, config=AgentConfig(max_turns=10))

    note = client.requests[-1]["messages"][-1]["content"][-1]
    assert note == {"type": "text", "text": "[Turn 1 of 10 used; 9 left.]"}


def test_budget_note_asks_to_finish_when_turns_run_low():
    assert "Finish now" not in budget_note(6, 10, ["submit_manifest"])
    assert budget_note(7, 10, ["submit_manifest"]).endswith(
        "Finish now: call submit_manifest with what you have."
    )
    assert "Finish now" not in budget_note(9, 10, [])  # no terminal tool to call


def test_usage_is_added_up_over_turns():
    client = FakeClient(
        [
            reply(
                tool_use("echo", {"value": "x"}),
                stop_reason="tool_use",
                usage={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cache_creation_input_tokens": 900,
                },
            ),
            reply(
                text("ok"),
                usage={"input_tokens": 30, "output_tokens": 5, "cache_read_input_tokens": 900},
            ),
        ]
    )

    result, events = run(client)

    assert result.usage.as_dict() == {
        "input_tokens": 130,
        "output_tokens": 25,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 900,
    }
    assert [e["usage"]["output_tokens"] for e in events if e["type"] == "stop"] == [20, 5]
    assert not any(e["type"] == "cache_miss" for e in events)


def test_failed_run_still_reports_turns_and_usage():
    looping = [reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use") for _ in range(2)]

    with pytest.raises(AgentError) as raised:
        run(FakeClient(looping), config=AgentConfig(max_turns=2))

    assert raised.value.turns == 2
    assert raised.value.usage.input_tokens == 20


def test_models_with_a_refusal_fallback_use_it():
    client = FakeClient([reply(text("ok"))])

    run(client, config=AgentConfig(model="claude-opus-5-5"))

    request = client.requests[0]
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"


def test_fallback_can_be_turned_off():
    client = FakeClient([reply(text("ok"))])

    run(client, config=AgentConfig(model="claude-opus-5-5", fallbacks=False))

    assert "fallbacks" not in client.requests[0]


def test_turn_that_reads_nothing_from_the_cache_is_reported():
    client = FakeClient(
        [
            reply(tool_use("echo", {"value": "x"}), stop_reason="tool_use"),  # no cache read
            reply(text("ok")),
        ]
    )

    _, events = run(client)

    assert [e for e in events if e["type"] == "cache_miss"] == [{"type": "cache_miss", "turn": 2}]


def test_cached_prefix_is_the_same_every_turn():
    """The tools and the system prompt come first in the cached prefix: if either changes
    between turns, every turn misses the cache."""
    client = FakeClient(
        [reply(tool_use("echo", {"value": str(i)}), stop_reason="tool_use") for i in range(3)]
        + [reply(text("ok"))]
    )

    run(client, terminal_registry(), system="Be careful.")

    first = client.requests[0]
    for request in client.requests[1:]:
        assert request["tools"] == first["tools"]
        assert request["system"] == first["system"]
