from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator


class MetadataInput(BaseModel):
    title: str | None = None
    media_type: str | None = None


class AnalyzeRequest(BaseModel):
    language: str
    mode: Literal["text", "metadata"]
    text: str | None = None
    metadata: MetadataInput | None = None

    @model_validator(mode="after")
    def check_required_fields(self) -> "AnalyzeRequest":
        if self.mode == "text" and not self.text:
            raise ValueError("text is required when mode is 'text'")
        if self.mode == "metadata" and (
            not self.metadata or not self.metadata.title
        ):
            raise ValueError("metadata.title is required when mode is 'metadata'")
        return self


class VocabDistribution(BaseModel):
    n5: float
    n4: float
    n3: float
    n2_plus: float
    unknown: float


class Stats(BaseModel):
    avg_sentence_len: float
    kanji_density: float
    ttr: float
    jreadability: float | None


class Contributions(BaseModel):
    vocab: float
    grammar: float
    syntax: float
    baseline: float


class Evidence(BaseModel):
    vocab_distribution: VocabDistribution
    grammar_points: list[str]
    stats: Stats
    contributions: Contributions


class Difficulty(BaseModel):
    score: float
    band: str
    scale: str
    jlpt_equivalent: str


class VocabItem(BaseModel):
    lemma: str
    count: int


class AnalyzeResponse(BaseModel):
    analyzer_version: str
    language: str
    difficulty: Difficulty
    segment: None
    confidence: Literal["full_text", "sample", "metadata_inference"]
    evidence: Evidence
    vocab_profile: list[VocabItem]


class NormalizeRequest(BaseModel):
    language: str
    words: list[str]


class NormalizeItem(BaseModel):
    surface: str
    lemma: str
    freq_rank: int | None
    level: str | None
