# zth-scoring

日语学习资料难度评分模块。

## 安装

```bash
pip install -e ".[dev]"
```

## 启动

```bash
uvicorn scoring.api:app --reload
```

服务启动后访问 http://localhost:8000/docs 查看 API 文档。

## 测试

```bash
pytest
```

## 快速示例

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"language":"ja","mode":"text","text":"日本語のテスト文章です。"}'
```
