#!/usr/bin/env bash
set -euo pipefail

# Launch TensorRAG-Engine (deterministic extractive mode) alongside NanoLLM live SSE evaluation.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true
export NO_PROXY="127.0.0.1,localhost"

TENSOR_RAG_DIR="${TENSOR_RAG_DIR:-../tensor-rag-engine}"
PORT="${TENSOR_RAG_PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

if [ ! -d "${TENSOR_RAG_DIR}" ]; then
  echo "Error: TensorRAG-Engine directory not found at '${TENSOR_RAG_DIR}'."
  exit 1
fi

TENSOR_RAG_PYTHON="${TENSOR_RAG_DIR}/.venv/bin/python3"
if [ ! -x "${TENSOR_RAG_PYTHON}" ]; then
  TENSOR_RAG_PYTHON="python3"
fi

if curl -sf "http://127.0.0.1:6333/healthz" > /dev/null 2>&1; then
  echo "Detected Qdrant on 127.0.0.1:6333; starting TensorRAG-Engine against live Qdrant..."
  (
    cd "${TENSOR_RAG_DIR}"
    TENSOR_RAG_LLM_PROVIDER=deterministic_extractive \
      "${TENSOR_RAG_PYTHON}" -m uvicorn tensor_rag.api:app --host 127.0.0.1 --port "${PORT}" \
      > /tmp/tensor_rag_live_eval.log 2>&1
  ) &
else
  echo "Qdrant not running on :6333; starting TensorRAG-Engine with ephemeral in-memory Qdrant + corpus.jsonl..."
  (
    cd "${TENSOR_RAG_DIR}"
    TENSOR_RAG_LLM_PROVIDER=deterministic_extractive \
      "${TENSOR_RAG_PYTHON}" -c "
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uvicorn
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import AsyncQdrantClient, models
from tensor_rag.api import EngineRuntimeState, _load_initial_reranker, create_app
from tensor_rag.config import settings
from tensor_rag.generator import GroundedLLMGenerator
from tensor_rag.ingestion import deterministic_point_uuid, load_corpus_jsonl
from tensor_rag.retrieval import HybridRetriever

async def build_in_memory_state():
    ac = AsyncQdrantClient(location=':memory:')
    await ac.create_collection(
        collection_name=settings.collection_name,
        vectors_config={'dense': models.VectorParams(size=settings.dense_dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={'bm25': models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    dense_emb = TextEmbedding(model_name=settings.dense_model_name, cache_dir=str(settings.cache_dir))
    sparse_emb = SparseTextEmbedding(model_name=settings.sparse_model_name, cache_dir=str(settings.cache_dir))
    chunks = load_corpus_jsonl(settings.corpus_path)
    texts = [f'{c.title}\n{c.text}' for c in chunks]
    d_vecs = list(dense_emb.embed(texts, batch_size=64))
    s_vecs = list(sparse_emb.embed(texts, batch_size=64))
    pts = [
        models.PointStruct(
            id=deterministic_point_uuid(c.doc_id),
            vector={'dense': dv.tolist(), 'bm25': models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())},
            payload={'doc_id': c.doc_id, 'title': c.title, 'text': c.text, 'domain': c.domain, 'metadata': c.metadata},
        )
        for c, dv, sv in zip(chunks, d_vecs, s_vecs, strict=True)
    ]
    await ac.upsert(collection_name=settings.collection_name, points=pts, wait=True)
    retriever = HybridRetriever(async_client=ac, cfg=settings, dense_embedder=dense_emb, sparse_embedder=sparse_emb, fallback_corpus=chunks)
    return EngineRuntimeState(
        cfg=settings,
        retriever=retriever,
        default_reranker=_load_initial_reranker(settings),
        generator=GroundedLLMGenerator(settings),
        cpu_pool=ThreadPoolExecutor(max_workers=settings.cpu_pool_max_workers),
    )

state = asyncio.run(build_in_memory_state())
app = create_app(cfg=settings, custom_state=state)
uvicorn.run(app, host='127.0.0.1', port=${PORT})
" > /tmp/tensor_rag_live_eval.log 2>&1
  ) &
fi

SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 45); do
  if curl -sf "${URL}/health" > /dev/null 2>&1; then
    echo "TensorRAG-Engine is healthy."
    break
  fi
  sleep 1
done

if ! curl -sf "${URL}/health" > /dev/null 2>&1; then
  echo "TensorRAG-Engine failed to become healthy. Check /tmp/tensor_rag_live_eval.log"
  exit 1
fi

.venv/bin/python3 scripts/evaluate_factuality.py \
  --client-mode live \
  --tensor-rag-url "${URL}" \
  --test-set benchmarks/factuality_live_tensorrag_25.json \
  --skip-lora \
  --output-prefix factuality_live
