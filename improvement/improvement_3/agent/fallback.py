"""Safe typed errors and deterministic terminal fallback mapping."""


class EngineError(Exception):
    """Expose only a canonical reason code; never persist provider exception text."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def terminal_for(code: str) -> str:
    """Distinguish timeouts, invalid infrastructure and planned abstention."""
    if code == "DEADLINE_EXCEEDED":
        return "timed_out"
    if code in {"CACHE_INTEGRITY_ERROR", "TRACE_WRITE_FAILED", "RESOURCE_UNAVAILABLE"}:
        return "failed"
    return "abstained"
