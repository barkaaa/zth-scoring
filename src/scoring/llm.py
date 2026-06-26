from typing import Any, Protocol


class LLMClient(Protocol):
    def complete(self, prompt: str, **kwargs: Any) -> str: ...


class StubLLMClient:
    def complete(self, prompt: str, **kwargs: Any) -> str:
        return ""
