from . import ANALYZER_VERSION

# Per-character threshold for "full_text" confidence.
# Japanese has high information density; a few hundred chars already constitute
# a complete article, so 600 is appropriate where 2000 would be for Latin scripts.
FULL_TEXT_MIN_CHARS = 600  # len(str) counts Unicode code points, not bytes
from .evidence.extractor import EvidenceExtractor
from .features.objective import ObjectiveFeatureExtractor
from .fusion import PARAMS, band_to_jlpt, fuse_score, score_to_band
from .langpacks.base import LanguagePack
from .llm import LLMClient
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    Contributions,
    Difficulty,
    Evidence,
    NormalizeItem,
)


class Pipeline:
    def __init__(self, llm: LLMClient, langpack: LanguagePack) -> None:
        self._feature_extractor = ObjectiveFeatureExtractor(langpack)
        self._evidence_extractor = EvidenceExtractor(llm)
        self._langpack = langpack

    def analyze(self, req: AnalyzeRequest) -> AnalyzeResponse:
        text = req.text or ""

        features = self._feature_extractor.extract(text)
        grammar_points = self._evidence_extractor.extract(text)
        result = fuse_score(features)
        score = result.score
        band = score_to_band(score)

        if req.mode == "metadata":
            confidence = "metadata_inference"
        elif len(text) >= FULL_TEXT_MIN_CHARS:
            confidence = "full_text"
        else:
            confidence = "sample"

        return AnalyzeResponse(
            analyzer_version=ANALYZER_VERSION,
            language=req.language,
            difficulty=Difficulty(
                score=score,
                band=band,
                scale="zth_v1",
                jlpt_equivalent=band_to_jlpt(band),
            ),
            segment=None,
            confidence=confidence,
            evidence=Evidence(
                vocab_distribution=features["vocab_distribution"],
                grammar_points=grammar_points,
                stats=features["stats"],
                contributions=Contributions(
                    vocab=round(PARAMS.vocab_weight * result.vocab_sub, 2),
                    grammar=0.0,
                    syntax=round(PARAMS.syntax_weight * result.syntax_sub, 2),
                    baseline=0.0,
                ),
            ),
            vocab_profile=features["vocab_profile"],
        )

    def normalize(self, language: str, words: list[str]) -> list[NormalizeItem]:
        result = []
        for word in words:
            lemma = self._langpack.normalize_word(word)
            result.append(
                NormalizeItem(
                    surface=word,
                    lemma=lemma,
                    freq_rank=None,  # TODO(M1-7): freq_rank not yet implemented
                    level=self._langpack.lookup_level(lemma),
                )
            )
        return result
