from pathlib import Path

import pytest

from scoring import ANALYZER_VERSION
from scoring.fusion import band_to_jlpt, score_to_band
from scoring.langpacks.ja import FUNCTIONAL_LEMMAS, JapanesePack, preprocess_text
from scoring.llm import StubLLMClient
from scoring.pipeline import FULL_TEXT_MIN_CHARS, Pipeline
from scoring.schemas import AnalyzeRequest, MetadataInput

# ~800-char NHK-style text used for the confidence regression test (M1-7 bug:
# texts under 2000 chars were always classified as "sample").
_NHK_STYLE_800 = (
    "日本では毎年多くの学生が大学に進学します。"
    "近年、大学の数が増加しており、学生の選択肢も広がっています。"
    "一方で、少子化の影響により、大学への入学者数は減少傾向にあります。"
    "このような状況の中で、大学は教育の質を高めるための様々な取り組みを行っています。"
    "特に、国際化への対応として、英語による授業の充実や、留学プログラムの拡充が進められています。"
    "また、産業界との連携を強化し、学生が社会で活躍できる実践的な能力を育てることも重要な課題となっています。"
    "政府も大学教育の改革を支援するため、各種の政策を実施しています。"
    "奨学金制度の充実や、研究費の増額なども、その一環として位置づけられています。"
    "今後も、社会の変化に対応した大学教育のあり方について、継続的な議論が必要です。"
    "学生一人ひとりが自分の可能性を最大限に発揮できるような環境を整えることが、"
    "大学と社会共通の目標と言えるでしょう。"
    "さらに、デジタル化の進展に伴い、オンライン授業の普及も加速しています。"
    "これにより、地理的な制約を超えた学習機会の提供が可能となっています。"
    "各大学は独自のカリキュラムを構築し、時代のニーズに応えた人材育成に努めています。"
    "就職支援の充実も急務であり、企業との共同研究や実習制度の導入が進んでいます。"
    "国際的な視野を持つ学生を育てるためには、異文化理解や語学力の向上が不可欠です。"
    "大学院への進学率も年々高まっており、専門的な知識を深めることへの関心が高まっています。"
    "このような変化は、知識社会への移行を反映したものと言えます。"
    "また、地域社会との連携を強め、地域の発展に貢献できる人材を育成することも重要です。"
    "今後も、大学教育の充実に向けた取り組みが続けられることが期待されています。"
)

_FIXTURE_JLPT = Path(__file__).parent / "fixtures" / "jlpt"


@pytest.fixture(scope="module")
def ja() -> JapanesePack:
    return JapanesePack(jlpt_data_dir=_FIXTURE_JLPT)


@pytest.fixture
def pipeline() -> Pipeline:
    return Pipeline(llm=StubLLMClient(), langpack=JapanesePack(jlpt_data_dir=_FIXTURE_JLPT))


def test_analyze_text_mode_schema(pipeline: Pipeline) -> None:
    req = AnalyzeRequest(language="ja", mode="text", text="日本語のテスト文章です。")
    res = pipeline.analyze(req)
    assert res.analyzer_version == ANALYZER_VERSION
    assert res.language == "ja"
    assert res.difficulty.band.startswith("L")
    assert res.difficulty.scale == "zth_v1"
    assert res.segment is None


def test_confidence_long_text(pipeline: Pipeline) -> None:
    req = AnalyzeRequest(language="ja", mode="text", text="あ" * FULL_TEXT_MIN_CHARS)
    assert pipeline.analyze(req).confidence == "full_text"


def test_confidence_boundary_below(pipeline: Pipeline) -> None:
    """One char below threshold must stay sample."""
    req = AnalyzeRequest(language="ja", mode="text", text="あ" * (FULL_TEXT_MIN_CHARS - 1))
    assert pipeline.analyze(req).confidence == "sample"


def test_confidence_boundary_at(pipeline: Pipeline) -> None:
    """Exactly at threshold must flip to full_text."""
    req = AnalyzeRequest(language="ja", mode="text", text="あ" * FULL_TEXT_MIN_CHARS)
    assert pipeline.analyze(req).confidence == "full_text"


def test_confidence_nhk_style_regression(pipeline: Pipeline) -> None:
    """~800-char NHK-style article must be full_text (regression: was wrongly sample at 2000-char threshold)."""
    assert len(_NHK_STYLE_800) >= FULL_TEXT_MIN_CHARS, "fixture text too short — update _NHK_STYLE_800"
    req = AnalyzeRequest(language="ja", mode="text", text=_NHK_STYLE_800)
    assert pipeline.analyze(req).confidence == "full_text"


def test_confidence_short_text(pipeline: Pipeline) -> None:
    req = AnalyzeRequest(language="ja", mode="text", text="短い")
    assert pipeline.analyze(req).confidence == "sample"


def test_confidence_metadata_mode(pipeline: Pipeline) -> None:
    req = AnalyzeRequest(
        language="ja",
        mode="metadata",
        metadata=MetadataInput(title="葬送のフリーレン", media_type="anime"),
    )
    assert pipeline.analyze(req).confidence == "metadata_inference"


def test_normalize_same_length(pipeline: Pipeline) -> None:
    words = ["走った", "遅刻", "電車"]
    result = pipeline.normalize("ja", words)
    assert len(result) == len(words)
    for item in result:
        assert item.surface in words


@pytest.mark.parametrize(
    "score,expected_band",
    [
        (1.0, "L1"),
        (1.5, "L2"),
        (5.4, "L5"),
        (9.5, "L10"),
        (10.0, "L10"),
        (4.5, "L5"),
        (5.5, "L6"),
        (9.499, "L9"),
    ],
)
def test_score_to_band_boundaries(score: float, expected_band: str) -> None:
    assert score_to_band(score) == expected_band


def test_band_to_jlpt_mapping() -> None:
    assert band_to_jlpt("L1") == "below_n5"
    assert band_to_jlpt("L5") == "n3_early"
    assert band_to_jlpt("L10") == "above_n1"


def test_analyze_deterministic(pipeline: Pipeline) -> None:
    req = AnalyzeRequest(language="ja", mode="text", text="日本語の学習は難しい。")
    r1 = pipeline.analyze(req)
    r2 = pipeline.analyze(req)
    assert r1.difficulty.score == r2.difficulty.score
    assert r1.difficulty.band == r2.difficulty.band


# ── M1-5: Sudachi tokenization & normalization ────────────────────────────────

def test_inflection_restore_tta(ja: JapanesePack) -> None:
    """走った → lemma 走る (活用还原)."""
    tokens = ja.tokenize("走った")
    assert any(t.lemma == "走る" for t in tokens)


def test_inflection_restore_mashita(ja: JapanesePack) -> None:
    """食べました contains lemma 食べる."""
    tokens = ja.tokenize("食べました")
    assert any(t.lemma == "食べる" for t in tokens)


def test_vocab_profile_excludes_particles(pipeline: Pipeline) -> None:
    """は・へ (助詞) must not appear in vocab_profile."""
    req = AnalyzeRequest(language="ja", mode="text", text="私は学校へ行く。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "は" not in lemmas
    assert "へ" not in lemmas


def test_proper_noun_flagged_and_excluded(ja: JapanesePack, pipeline: Pipeline) -> None:
    """東京 must be flagged is_proper_noun and excluded from vocab_profile."""
    tokens = ja.tokenize("東京は大きい都市です。")
    tokyo = next((t for t in tokens if t.surface == "東京"), None)
    assert tokyo is not None
    assert tokyo.is_proper_noun is True

    req = AnalyzeRequest(language="ja", mode="text", text="東京は大きい都市です。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "東京" not in lemmas


def test_numeric_excluded_from_vocab_profile(pipeline: Pipeline) -> None:
    """数詞 (三→3) must not enter vocab_profile."""
    req = AnalyzeRequest(language="ja", mode="text", text="三人の学生がいる。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "3" not in lemmas
    assert "三" not in lemmas


def test_nfkc_no_error(pipeline: Pipeline) -> None:
    """全角英数字 input must not raise and must return a valid response."""
    req = AnalyzeRequest(language="ja", mode="text", text="ＡＢＣ１２３")
    res = pipeline.analyze(req)
    assert res is not None


def test_vocab_profile_deterministic(pipeline: Pipeline) -> None:
    """Same text analyzed twice must yield identical vocab_profile."""
    req = AnalyzeRequest(language="ja", mode="text", text="日本語の学習は難しい。")
    r1 = pipeline.analyze(req)
    r2 = pipeline.analyze(req)
    assert sorted((v.lemma, v.count) for v in r1.vocab_profile) == sorted(
        (v.lemma, v.count) for v in r2.vocab_profile
    )


# ── M1 closeout: input noise stripping before tokenization ───────────────────

def test_preprocess_removes_url_fragments_from_vocab_profile(pipeline: Pipeline) -> None:
    text = "詳細は https://www3.nhk.or.jp/newsweb/na/na-k10015149471000#anchor-003 経済です。"
    res = pipeline.analyze(AnalyzeRequest(language="ja", mode="text", text=text))
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "https" not in lemmas
    assert "newsweb" not in lemmas
    assert "Na" not in lemmas
    assert "k" not in lemmas
    assert "経済" in lemmas


def test_preprocess_markdown_link_keeps_visible_text(pipeline: Pipeline) -> None:
    text = "[詳細](https://example.com/newsweb)を見ます。"
    res = pipeline.analyze(AnalyzeRequest(language="ja", mode="text", text=text))
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "詳細" in lemmas
    assert "https" not in lemmas
    assert "example" not in lemmas
    assert "newsweb" not in lemmas


def test_preprocess_preserves_real_latin_and_katakana_terms(pipeline: Pipeline) -> None:
    text = "SNSとAIとミサイルについて話す。"
    res = pipeline.analyze(AnalyzeRequest(language="ja", mode="text", text=text))
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "SNS" in lemmas
    assert "AI" in lemmas
    assert "ミサイル" in lemmas


def test_preprocess_removes_isolated_ascii_fragments() -> None:
    assert preprocess_text("Na k g 日本語の学習") == "日本語の学習"


def test_preprocess_clean_text_idempotent() -> None:
    text = "日本語の学習は難しい。SNSとAIを使います。"
    assert preprocess_text(text) == text


def test_preprocess_deterministic() -> None:
    text = "[詳細](https://example.com) Na k g SNS ミサイル"
    assert preprocess_text(text) == preprocess_text(text)


# ── M1-6: JLPT level lookup & vocab_distribution ─────────────────────────────

def test_lookup_level_water(ja: JapanesePack) -> None:
    """水 → n5 (basic N5 noun)."""
    assert ja.lookup_level("水") == "n5"


def test_lookup_level_keizai(ja: JapanesePack) -> None:
    """経済 → n2 (as defined in fixture word list)."""
    assert ja.lookup_level("経済") == "n2"


def test_lookup_level_takes_simplest(ja: JapanesePack) -> None:
    """解決 appears in fixture at both n3 and n2; must resolve to n3 (simpler)."""
    assert ja.lookup_level("解決") == "n3"


def test_lookup_level_unknown(ja: JapanesePack) -> None:
    """Invented non-word → None (unknown / out-of-vocabulary)."""
    assert ja.lookup_level("フガフガ造語テスト") is None


def test_vocab_distribution_token_weighted(pipeline: Pipeline) -> None:
    """N5 word repeated more times raises n5 fraction (token-weighted, not type-weighted)."""
    # 水×3 (n5) + 経済×1 (n2) → n5 fraction ≈ 0.75
    req_many = AnalyzeRequest(language="ja", mode="text", text="水水水経済")
    # 水×1 (n5) + 経済×1 (n2) → n5 fraction = 0.50
    req_one = AnalyzeRequest(language="ja", mode="text", text="水経済")
    dist_many = pipeline.analyze(req_many).evidence.vocab_distribution
    dist_one = pipeline.analyze(req_one).evidence.vocab_distribution
    assert dist_many.n5 > dist_one.n5


def test_vocab_distribution_sums_to_one(pipeline: Pipeline) -> None:
    """All buckets must sum to 1.0 (within float tolerance)."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    dist = pipeline.analyze(req).evidence.vocab_distribution
    total = dist.n5 + dist.n4 + dist.n3 + dist.n2_plus + dist.unknown
    assert abs(total - 1.0) < 1e-6


def test_vocab_distribution_inflected_lookup(ja: JapanesePack) -> None:
    """食べた normalizes to 食べる; that lemma must hit n5 in the word list."""
    lemma = ja.normalize_word("食べた")
    assert ja.lookup_level(lemma) == "n5"


def test_missing_jlpt_data_raises(tmp_path: Path) -> None:
    """FileNotFoundError raised on first lookup_level when words.tsv is absent."""
    pack = JapanesePack(jlpt_data_dir=tmp_path / "nonexistent")
    with pytest.raises(FileNotFoundError, match="nonexistent"):
        pack.lookup_level("水")


# ── M1-5 補完: 複合助詞フラグメントフィルタリング ────────────────────────────────

def test_nitsuite_tsuku_not_in_vocab_profile(pipeline: Pipeline) -> None:
    """「について」splits to に+つく+て; つく must not appear in vocab_profile."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "つく" not in lemmas


def test_nitsuite_unknown_bucket_clean(pipeline: Pipeline) -> None:
    """After filtering つく, unknown bucket is 0 for 経済の問題について話します (all three
    real content words — 経済/問題/話す — have known JLPT levels in the fixture)."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    dist = pipeline.analyze(req).evidence.vocab_distribution
    assert dist.unknown == 0.0


def test_nitsuite_distribution_clean(pipeline: Pipeline) -> None:
    """経済(n2_plus) + 問題(n4) + 話す(n5) = 3 tokens → each bucket 1/3, unknown=0."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    dist = pipeline.analyze(req).evidence.vocab_distribution
    assert abs(dist.n5 - 1 / 3) < 1e-6
    assert abs(dist.n4 - 1 / 3) < 1e-6
    assert dist.n3 == 0.0
    assert abs(dist.n2_plus - 1 / 3) < 1e-6
    assert dist.unknown == 0.0


def test_gakusei_nitsuite_no_content(pipeline: Pipeline) -> None:
    """「学生について話す」— について must not contribute any content word."""
    req = AnalyzeRequest(language="ja", mode="text", text="学生について話す。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert "つく" not in lemmas
    # 話す is a real content word and must still be present
    assert "話す" in lemmas


@pytest.mark.parametrize("text,forbidden_lemma", [
    ("問題に対して解決策を考える。", "対する"),
    ("経験によって成長する。", "よる"),
    ("学生として勉強する。", "為る"),
    ("現在における問題について話す。", "おく"),
    ("現在における問題について話す。", "つく"),
])
def test_compound_particle_fragments_excluded(
    pipeline: Pipeline, text: str, forbidden_lemma: str
) -> None:
    """Compound-particle verb fragments must not appear in vocab_profile."""
    req = AnalyzeRequest(language="ja", mode="text", text=text)
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    assert forbidden_lemma not in lemmas


def test_real_content_words_unaffected(pipeline: Pipeline) -> None:
    """経済/問題/話す/経験/現在 still recognised with correct JLPT levels after filter."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    res = pipeline.analyze(req)
    lemmas = {item.lemma for item in res.vocab_profile}
    # All three real content words must still be present
    assert "経済" in lemmas
    assert "問題" in lemmas
    assert "話す" in lemmas
    # And their JLPT levels via lookup must be unchanged
    assert pipeline._langpack.lookup_level("経済") == "n2"
    assert pipeline._langpack.lookup_level("問題") == "n4"
    assert pipeline._langpack.lookup_level("話す") == "n5"


# ── M1-7: 难度融合算法 ───────────────────────────────────────────────────────────

def test_hard_vocab_scores_higher_than_easy(pipeline: Pipeline) -> None:
    """Text dominated by N2+ words must outscore text dominated by N5 words."""
    easy = AnalyzeRequest(language="ja", mode="text", text="水水水水水水")
    hard = AnalyzeRequest(language="ja", mode="text", text="経済概念懸念")
    assert pipeline.analyze(hard).difficulty.score > pipeline.analyze(easy).difficulty.score


def test_higher_hard_density_ranks_higher(pipeline: Pipeline) -> None:
    """Increasing N2+ density must raise the score (uses 10 % vs 20 % to avoid saturation)."""
    # 水×9 + 経済×1 → ~10 % N2+ content tokens
    low_hard  = AnalyzeRequest(language="ja", mode="text", text="水水水水水水水水水経済")
    # 水×8 + 経済×2 → ~20 % N2+ content tokens
    high_hard = AnalyzeRequest(language="ja", mode="text", text="水水水水水水水水経済経済")
    assert pipeline.analyze(high_hard).difficulty.score > pipeline.analyze(low_hard).difficulty.score


def test_contributions_populated(pipeline: Pipeline) -> None:
    """vocab and syntax contributions must both be non-zero for a normal text."""
    req = AnalyzeRequest(language="ja", mode="text", text="経済の問題について話します。")
    c = pipeline.analyze(req).evidence.contributions
    assert c.vocab > 0.0
    assert c.syntax > 0.0


def test_fusion_params_exported() -> None:
    """PARAMS must be importable and its weights must sum to 1.0."""
    from scoring.fusion import PARAMS
    assert hasattr(PARAMS, "vocab_weight")
    assert hasattr(PARAMS, "hard_tail_k")
    assert PARAMS.vocab_weight + PARAMS.syntax_weight == pytest.approx(1.0)


# ── M1-7 修正:稀释陷阱护栏 ──────────────────────────────────────────────────────

def _make_features(dist: "VocabDistribution", avg_sentence_len: float) -> dict:
    from scoring.schemas import Stats
    return {
        "vocab_distribution": dist,
        "stats": Stats(avg_sentence_len=avg_sentence_len, kanji_density=0.0, ttr=0.0, jreadability=None),
    }


def test_dilution_trap_n2_novel_guard() -> None:
    """核心护栏:N2 小说参照分布必须落入 L7+(≥6.5),不得被 N5 多数稀释到 N3 区间。

    纯加权平均在该分布下得分约 4.6(N3 水平),因为 50 % N5 词压低了均值。
    hard-tail 放大必须将分数推至 ≥ 6.5,否则说明算法退化回了纯加权平均。
    """
    from scoring.fusion import fuse_score
    from scoring.schemas import VocabDistribution
    dist = VocabDistribution(n5=0.50, n4=0.20, n3=0.15, n2_plus=0.12, unknown=0.03)
    result = fuse_score(_make_features(dist, avg_sentence_len=22.0))
    assert result.score >= 6.5, (
        f"N2 小说分布得 {result.score},期望 ≥ 6.5。"
        "hard-tail 放大可能退化为纯加权平均。"
    )


def test_unknown_density_monotonicity() -> None:
    """固定其他桶、仅升高 unknown 占比,最终难度分必须严格单调递增。"""
    from scoring.fusion import fuse_score
    from scoring.schemas import VocabDistribution
    unknowns = [0.03, 0.06, 0.09]
    scores = []
    for unk in unknowns:
        dist = VocabDistribution(
            n5=0.50 - (unk - 0.03),  # 减少 n5 以保持总和为 1.0
            n4=0.20, n3=0.15, n2_plus=0.12, unknown=unk,
        )
        scores.append(fuse_score(_make_features(dist, avg_sentence_len=22.0)).score)
    assert scores[0] < scores[1] < scores[2], (
        f"unknown 密度递增时分数未单调递增:{scores}"
    )


def test_simple_reader_low_score() -> None:
    """简单读物参照分布必须落入低区间(≤3.0,L1–L3)。"""
    from scoring.fusion import fuse_score
    from scoring.schemas import VocabDistribution
    dist = VocabDistribution(n5=0.85, n4=0.12, n3=0.03, n2_plus=0.0, unknown=0.0)
    result = fuse_score(_make_features(dist, avg_sentence_len=7.0))
    assert result.score <= 3.0, (
        f"简单读物分布得 {result.score},期望 ≤ 3.0。"
    )


def test_functional_lemmas_all_covered(ja: JapanesePack) -> None:
    """Every lemma in FUNCTIONAL_LEMMAS must produce is_content=False when tokenized
    inside a representative compound-particle phrase."""
    phrase_map = {
        "つく": "について",
        "対する": "に対して",
        "よる": "によって",
        "為る": "として",
        "言う": "という",
        "おく": "における",
        "関する": "に関して",
    }
    for lemma, phrase in phrase_map.items():
        assert lemma in FUNCTIONAL_LEMMAS, f"{lemma} missing from FUNCTIONAL_LEMMAS"
        tokens = ja.tokenize(phrase)
        matched = [t for t in tokens if t.lemma == lemma]
        assert matched, f"lemma {lemma!r} not found in tokenization of {phrase!r}"
        for t in matched:
            assert not t.is_content, (
                f"lemma {lemma!r} from {phrase!r} should have is_content=False"
            )
