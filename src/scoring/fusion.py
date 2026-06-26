from dataclasses import dataclass

SCALE_BANDS: list[tuple[str, float, float, str]] = [
    ("L1",  1.0,  1.5,  "below_n5"),
    ("L2",  1.5,  2.5,  "n5"),
    ("L3",  2.5,  3.5,  "n4_early"),
    ("L4",  3.5,  4.5,  "n4_late"),
    ("L5",  4.5,  5.5,  "n3_early"),
    ("L6",  5.5,  6.5,  "n3_late"),
    ("L7",  6.5,  7.5,  "n2_early"),
    ("L8",  7.5,  8.5,  "n2_late"),
    ("L9",  8.5,  9.5,  "n1"),
    ("L10", 9.5, 10.0,  "above_n1"),
]


@dataclass
class FusionParams:
    """All fusion coefficients in one place — M3 calibration only touches this class."""

    # Vocab level anchors: map each JLPT bucket to a position on the [1, 10] scale.
    anchor_n5: float = 2.0       # 初始值,待 M3 锚定校准
    anchor_n4: float = 4.0       # 初始值,待 M3 锚定校准
    anchor_n3: float = 6.0       # 初始值,待 M3 锚定校准
    anchor_n2_plus: float = 9.0  # 初始值,待 M3 锚定校准
    anchor_unknown: float = 9.8  # 初始值,待 M3 锚定校准

    # Hard-tail amplification: pulls the weighted-average base toward 10 in proportion
    # to (n2_plus + unknown) density.  k=0 → pure weighted average (easy words dilute);
    # k=4.5 ensures a 15 % hard-word density overcomes N5-dilution and lands in L7+.
    hard_tail_k: float = 4.5     # 初始值,待 M3 锚定校准

    # Syntax sub-score: single-factor linear mapping from avg_sentence_len.
    # kanji_density and ttr are NOT included — their correlation with difficulty is
    # weak and introduces noise; they remain available in stats for display only.
    syntax_base_len: float = 8.0  # sentences ≤ this get no length penalty; 初始值
    syntax_slope: float = 0.10    # score added per morpheme above base; 初始值

    # Final fusion weights (must sum to 1.0 for interpretability)
    vocab_weight: float = 0.75    # 初始值,待 M3 锚定校准
    syntax_weight: float = 0.25   # 初始值,待 M3 锚定校准


# Module-level default instance — M3 calibration only changes values here.
PARAMS = FusionParams()


@dataclass
class FusionResult:
    score: float       # final clamped score [1.0, 10.0]
    vocab_sub: float   # vocab sub-score before weighting [1.0, 10.0]
    syntax_sub: float  # syntax sub-score before weighting [1.0, 10.0]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _vocab_sub(dist, params: FusionParams) -> float:
    """Compute vocab difficulty sub-score in [1, 10].

    Weighted average alone is diluted by the majority of N5 tokens that appear
    even in difficult Japanese texts.  The hard-tail term amplifies the score by
    pulling it toward 10 in proportion to (n2_plus + unknown) density, ensuring
    that a 15 % hard-word tail is not washed out by the 50 % N5 majority.
    """
    base = (
        params.anchor_n5 * dist.n5
        + params.anchor_n4 * dist.n4
        + params.anchor_n3 * dist.n3
        + params.anchor_n2_plus * dist.n2_plus
        + params.anchor_unknown * dist.unknown
    )
    hard_density = dist.n2_plus + dist.unknown
    amplified = base + params.hard_tail_k * hard_density * (10.0 - base)
    return _clamp(amplified, 1.0, 10.0)


def _syntax_sub(stats, params: FusionParams) -> float:
    """Compute syntax difficulty sub-score in [1, 10].

    Single-factor: avg_sentence_len only.
    syntax_sub = clamp(1.0 + syntax_slope × (avg_sentence_len − syntax_base_len), 1.0, 10.0)
    """
    score = 1.0 + params.syntax_slope * max(0.0, stats.avg_sentence_len - params.syntax_base_len)
    return _clamp(score, 1.0, 10.0)


def score_to_band(score: float) -> str:
    for band, low, high, _ in SCALE_BANDS:
        if band == "L10":
            if low <= score <= high:
                return band
        else:
            if low <= score < high:
                return band
    raise ValueError(f"Score {score} out of range [1.0, 10.0]")


def band_to_jlpt(band: str) -> str:
    for b, _, _, jlpt in SCALE_BANDS:
        if b == band:
            return jlpt
    raise ValueError(f"Unknown band: {band}")


def fuse_score(features: dict, params: FusionParams = PARAMS) -> FusionResult:
    """Fuse objective features into a single difficulty score."""
    vocab = _vocab_sub(features["vocab_distribution"], params)
    syntax = _syntax_sub(features["stats"], params)
    raw = params.vocab_weight * vocab + params.syntax_weight * syntax
    score = round(_clamp(raw, 1.0, 10.0), 1)
    return FusionResult(score=score, vocab_sub=round(vocab, 2), syntax_sub=round(syntax, 2))
