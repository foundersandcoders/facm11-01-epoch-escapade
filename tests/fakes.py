"""A fake API client, so the agent loop can be tested without a key or a network call."""

import copy
from types import SimpleNamespace


def text(value: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=value)


def tool_use(name: str, arguments: dict, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=arguments, id=call_id)


def reply(*blocks: SimpleNamespace, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeClient:
    """Returns the scripted replies in order and records every request it was sent."""

    def __init__(self, replies: list[SimpleNamespace]) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request) -> SimpleNamespace:
        # Deep-copy: the loop keeps appending to the same messages list after the call.
        self.requests.append(copy.deepcopy(request))
        if not self._replies:
            raise AssertionError("FakeClient ran out of scripted replies")
        return self._replies.pop(0)
