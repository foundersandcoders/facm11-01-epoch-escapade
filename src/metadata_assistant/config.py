"""Run-time settings for the agent loop.

Everything that was hard-coded in the first skeleton lives here, so it can be changed
without editing the loop and can be recorded in the audit trace later.
"""

import os
from dataclasses import dataclass

DEFAULT_MODEL = "claude-sonnet-4-6"


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    max_tokens: int = 16384
    max_turns: int = 10

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Build a config, letting environment variables override the defaults."""
        return cls(
            model=os.environ.get("METADATA_ASSISTANT_MODEL", DEFAULT_MODEL),
            max_tokens=int(os.environ.get("METADATA_ASSISTANT_MAX_TOKENS", cls.max_tokens)),
            max_turns=int(os.environ.get("METADATA_ASSISTANT_MAX_TURNS", cls.max_turns)),
        )
