import pytest
import httpx

from scoring import ANALYZER_VERSION
from scoring.api import app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


pytestmark = pytest.mark.anyio


async def test_health(client: httpx.AsyncClient) -> None:
    res = await client.get("/health")
    assert res.status_code == 200
    assert res.json()["version"] == ANALYZER_VERSION


async def test_analyze_text_mode_200(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/analyze",
        json={"language": "ja", "mode": "text", "text": "日本語のテスト文章です。"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["analyzer_version"] == ANALYZER_VERSION
    assert data["language"] == "ja"
    assert data["segment"] is None
    assert "difficulty" in data
    assert "evidence" in data
    assert "vocab_profile" in data


async def test_analyze_long_text_full_confidence(client: httpx.AsyncClient) -> None:
    from scoring.pipeline import FULL_TEXT_MIN_CHARS
    res = await client.post(
        "/analyze",
        json={"language": "ja", "mode": "text", "text": "あ" * FULL_TEXT_MIN_CHARS},
    )
    assert res.status_code == 200
    assert res.json()["confidence"] == "full_text"


async def test_analyze_short_text_sample_confidence(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/analyze",
        json={"language": "ja", "mode": "text", "text": "短い"},
    )
    assert res.status_code == 200
    assert res.json()["confidence"] == "sample"


async def test_analyze_metadata_confidence(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/analyze",
        json={
            "language": "ja",
            "mode": "metadata",
            "metadata": {"title": "葬送のフリーレン", "media_type": "anime"},
        },
    )
    assert res.status_code == 200
    assert res.json()["confidence"] == "metadata_inference"


async def test_analyze_text_mode_missing_text_422(client: httpx.AsyncClient) -> None:
    res = await client.post("/analyze", json={"language": "ja", "mode": "text"})
    assert res.status_code == 422


async def test_analyze_metadata_mode_missing_title_422(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/analyze",
        json={"language": "ja", "mode": "metadata", "metadata": {"media_type": "anime"}},
    )
    assert res.status_code == 422


async def test_analyze_unsupported_language_400(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/analyze",
        json={"language": "zh", "mode": "text", "text": "测试"},
    )
    assert res.status_code == 400


async def test_normalize_returns_correct_length(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/normalize",
        json={"language": "ja", "words": ["走った", "遅刻"]},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 2
    for item in data:
        assert "surface" in item
        assert "lemma" in item
        assert "freq_rank" in item
        assert "level" in item


async def test_normalize_unsupported_language_400(client: httpx.AsyncClient) -> None:
    res = await client.post(
        "/normalize",
        json={"language": "zh", "words": ["你好"]},
    )
    assert res.status_code == 400


async def test_normalize_inflected_form_returns_lemma(client: httpx.AsyncClient) -> None:
    """/normalize with 走った must return lemma 走る and real JLPT level n5."""
    res = await client.post("/normalize", json={"language": "ja", "words": ["走った"]})
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 1
    assert data[0]["surface"] == "走った"
    assert data[0]["lemma"] == "走る"
    assert data[0]["freq_rank"] is None
    assert data[0]["level"] == "n5"


async def test_normalize_known_word_returns_level(client: httpx.AsyncClient) -> None:
    """/normalize of N5 word 水 returns real level 'n5'."""
    res = await client.post("/normalize", json={"language": "ja", "words": ["水"]})
    assert res.status_code == 200
    data = res.json()
    assert data[0]["level"] == "n5"
