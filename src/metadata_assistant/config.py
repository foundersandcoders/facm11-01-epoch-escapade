"""Run-time settings for the agent loop.

Everything that was hard-coded in the first skeleton lives here, so it can be changed
without editing the loop and can be recorded in the audit trace later.
"""

import os
from dataclasses import dataclass

DEFAULT_MODEL = "claude-opus-5-5"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Models that accept the server-side refusal fallback (``fallbacks: "default"``).
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() not in ("0", "false", "no", "")


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    max_tokens: int = 16384
    # Enough to read, search, review a draft and submit on a long document (the gold set
    # goes up to 139 pages). The agent sees its remaining turns every turn.
    max_turns: int = 25
    # Extraction is judgement work; Claude Opus 5.5 would otherwise default to "medium".
    effort: str | None = "high"
    # When the model declines a request, the API retries it on another model (#16 risks).
    fallbacks: bool = True

    @property
    def uses_fallbacks(self) -> bool:
        return self.fallbacks and self.model in FALLBACK_MODELS

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Build a config, letting environment variables override the defaults."""
        effort = os.environ.get("METADATA_ASSISTANT_EFFORT", cls.effort) or None
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"METADATA_ASSISTANT_EFFORT must be one of: {', '.join(EFFORTS)}")
        return cls(
            model=os.environ.get("METADATA_ASSISTANT_MODEL", DEFAULT_MODEL),
            max_tokens=int(os.environ.get("METADATA_ASSISTANT_MAX_TOKENS", cls.max_tokens)),
            max_turns=int(os.environ.get("METADATA_ASSISTANT_MAX_TURNS", cls.max_turns)),
            effort=effort,
            fallbacks=_flag("METADATA_ASSISTANT_FALLBACKS", cls.fallbacks),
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
