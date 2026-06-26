from fastapi import FastAPI, HTTPException

from . import ANALYZER_VERSION
from .langpacks import get_langpack
from .llm import StubLLMClient
from .pipeline import Pipeline
from .schemas import AnalyzeRequest, AnalyzeResponse, NormalizeItem, NormalizeRequest

app = FastAPI(title="zth-scoring", version=ANALYZER_VERSION)


def _build_pipeline(language: str) -> Pipeline:
    try:
        langpack = get_langpack(language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Pipeline(llm=StubLLMClient(), langpack=langpack)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    pipeline = _build_pipeline(req.language)
    return pipeline.analyze(req)


@app.post("/normalize", response_model=list[NormalizeItem])
async def normalize(req: NormalizeRequest) -> list[NormalizeItem]:
    pipeline = _build_pipeline(req.language)
    return pipeline.normalize(req.language, req.words)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": ANALYZER_VERSION}
