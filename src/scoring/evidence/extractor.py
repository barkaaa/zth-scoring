from ..llm import LLMClient


class EvidenceExtractor:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def extract(self, text: str) -> list[str]:
        # TODO(M2): 调用 LLM 提取语法点
        _ = self._llm.complete(f"Extract grammar points: {text[:100]}")
        return []
