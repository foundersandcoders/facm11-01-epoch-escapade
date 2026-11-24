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


DEFAULT_MAX_FILE_MB = 50
DEFAULT_MAX_PAGES = 200


@dataclass(frozen=True)
class DocumentLimits:
    """Limits the document gate (#10) enforces before any LLM call.

    The defaults leave headroom over the gold set (largest 36 MB, longest 139 pages).
    """

    max_file_mb: float = DEFAULT_MAX_FILE_MB
    max_pages: int = DEFAULT_MAX_PAGES

    @property
    def max_bytes(self) -> int:
        return int(self.max_file_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> "DocumentLimits":
        return cls(
            max_file_mb=float(
                os.environ.get("METADATA_ASSISTANT_MAX_FILE_MB", DEFAULT_MAX_FILE_MB)
            ),
            max_pages=int(os.environ.get("METADATA_ASSISTANT_MAX_PAGES", DEFAULT_MAX_PAGES)),
        )
