"""NanoLLM-Eval-Lab v1.0: Transformer Decoder-only with KV-Cache & Factuality Evaluation Suite."""

from nanollm.attention_kv import CausalSelfAttentionWithKVCache, RotaryPositionalEmbedding
from nanollm.factuality_eval import (
    CitationMetrics,
    GroundednessMetrics,
    NLIGroundednessEvaluator,
    SingleExampleFactualityReport,
    evaluate_abstention,
    evaluate_citations,
)
from nanollm.model import NanoDecoderLM, NanoLLMConfig, RMSNorm, SwiGLUMLP, TransformerBlock
from nanollm.qlora_finetune import GroundedGenerationOutput, QLoRAAdapter, QLoRATrainingConfig
from nanollm.tensor_rag_client import (
    CitationClaim,
    RetrievedPassage,
    TensorRAGClient,
    TensorRAGStreamResult,
)

__all__ = [
    "CausalSelfAttentionWithKVCache",
    "CitationClaim",
    "CitationMetrics",
    "GroundedGenerationOutput",
    "GroundednessMetrics",
    "NLIGroundednessEvaluator",
    "NanoDecoderLM",
    "NanoLLMConfig",
    "QLoRAAdapter",
    "QLoRATrainingConfig",
    "RMSNorm",
    "RetrievedPassage",
    "RotaryPositionalEmbedding",
    "SingleExampleFactualityReport",
    "SwiGLUMLP",
    "TensorRAGClient",
    "TensorRAGStreamResult",
    "TransformerBlock",
    "evaluate_abstention",
    "evaluate_citations",
]
__version__ = "1.0.0"
