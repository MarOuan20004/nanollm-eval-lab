#!/usr/bin/env python3
"""Reproducible PEFT QLoRA 4-bit NF4 fine-tuning pipeline and structured JSON inference adapter.

Execution modes:
1. GPU mode (CUDA + bitsandbytes): Qwen/Qwen2.5-1.5B with 4-bit NF4 double quantization (r=16, alpha=32).
2. CPU LoRA / dry-run mode (FP32): EleutherAI/pythia-70m (or configured model) with PEFT LoRA adapters.

Provides QLoRAAdapter.load() and QLoRAAdapter.generate(prompt) returning the standardized
JSON contract {answer, citations, abstained} consumed by the factuality evaluation suite.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
from pydantic import BaseModel, ConfigDict, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("qlora_finetune")

CITATION_RE = re.compile(r"\[Doc\s+\d+\]")
ABSTAIN_TOKEN = "ABSTAIN_INSUFFICIENT_CONTEXT"


class GroundedGenerationOutput(BaseModel):
    """Standardized JSON contract consumed by the factuality evaluation suite."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., description="Generated answer with inline [Doc i] citation markers")
    citations: list[str] = Field(
        default_factory=list, description="Ordered list of extracted citation IDs"
    )
    abstained: bool = Field(
        default=False, description="True if the model abstains due to insufficient context"
    )


@dataclass
class QLoRATrainingConfig:
    """Hyperparameters for PEFT LoRA / QLoRA 4-bit NF4 fine-tuning."""

    model_id: str = "Qwen/Qwen2.5-1.5B"
    output_dir: Path = Path("artifacts/qlora_qwen25_cited_qa")
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_seq_len: int = 384
    batch_size: int = 2
    grad_accum_steps: int = 4
    learning_rate: float = 2e-4
    num_steps: int = 80
    dry_run: bool = False
    seed: int = 42


def _make_qa_item(
    docs: list[tuple[str, str]],
    question: str,
    answer: str,
    citations: list[str],
    abstained: bool,
) -> dict[str, str]:
    ctx = "\n".join(f"{cid} {text}" for cid, text in docs)
    return {
        "prompt": f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer (JSON):",
        "target": json.dumps(
            {"answer": answer, "citations": citations, "abstained": abstained},
            ensure_ascii=False,
        ),
    }


def build_grounded_citation_dataset(num_examples: int = 24) -> list[dict[str, str]]:
    """Build 24 distinct instruction-tuning examples for cited answering and abstention."""
    base_examples: list[dict[str, str]] = [
        # 14 Answerable single- and multi-citation examples
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Redis AOF persistence logs every write operation received by the server and replays them at startup.",
                ),
                (
                    "[Doc 2]",
                    "Memcached stores keys and values purely in volatile slab-allocated RAM.",
                ),
            ],
            "How does Redis AOF recover state after a server restart?",
            "Redis AOF logs every write command and replays the log on startup to rebuild state [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Kubernetes readiness probes control whether a Pod receives Service traffic.",
                ),
                (
                    "[Doc 2]",
                    "Liveness probes restart a container if the application deadlocks.",
                ),
            ],
            "What is the difference between Kubernetes readiness and liveness probes?",
            "Readiness probes gate Service traffic routing [Doc 1], whereas liveness probes trigger container restarts on deadlocks [Doc 2].",
            ["[Doc 1]", "[Doc 2]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Apache Parquet stores tables in columnar format with dictionary and run-length encoding.",
                ),
            ],
            "How does Apache Parquet organize tabular data on disk?",
            "Apache Parquet uses a columnar layout combined with dictionary and run-length encoding [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "ResNet residual blocks add an identity shortcut connection x + F(x) to ease gradient flow.",
                ),
            ],
            "Why do ResNet blocks include an identity shortcut connection?",
            "ResNet adds the identity shortcut x + F(x) so gradients propagate smoothly across deep layers [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "PyTorch Automatic Mixed Precision runs convolutions and GEMMs in FP16/BF16 while keeping master weights in FP32.",
                ),
            ],
            "How does PyTorch AMP accelerate training while preserving numerical stability?",
            "PyTorch AMP executes matrix multiplications in FP16/BF16 and maintains FP32 master weights [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Kafka topics are split into ordered partitions, each assigned to at most one consumer per consumer group.",
                ),
                (
                    "[Doc 2]",
                    "Consumer offsets track the last committed message position per partition.",
                ),
            ],
            "How do Kafka consumer groups parallelize topic consumption?",
            "Kafka splits topics into ordered partitions assigned to one consumer per group [Doc 1], tracking progress with committed offsets [Doc 2].",
            ["[Doc 1]", "[Doc 2]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "FAISS IVF indexes cluster database vectors into Voronoi cells via k-means and probe only nprobe centroids.",
                ),
            ],
            "How does FAISS IVF speed up approximate nearest-neighbor search?",
            "FAISS IVF partitions vectors into Voronoi cells with k-means and searches only nprobe cells [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Docker overlay2 stacks read-only image layers beneath a single writable container upperdir.",
                ),
            ],
            "How does Docker overlay2 manage image layers and container writes?",
            "Docker overlay2 mounts read-only image layers below one writable container upperdir [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "gRPC serializes structured messages using Protocol Buffers over persistent HTTP/2 streams.",
                ),
            ],
            "Which serialization format and transport protocol does gRPC use?",
            "gRPC encodes messages with Protocol Buffers and transmits them over HTTP/2 streams [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "LayerNorm normalizes activations across the feature dimension for each individual token independently of batch size.",
                ),
            ],
            "Along which dimension does LayerNorm compute mean and variance?",
            "LayerNorm normalizes across the feature dimension per token independently of batch size [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "LoRA freezes pretrained weights W0 and optimizes low-rank matrices A and B where delta W = (alpha / r) * B @ A.",
                ),
                (
                    "[Doc 2]",
                    "Matrix B is initialized to zero so delta W equals zero at step 0.",
                ),
            ],
            "Why does LoRA initialize matrix B to zeros?",
            "LoRA freezes base weights and adds (alpha / r) * B @ A [Doc 1], initializing B to zero so the initial model output is unchanged [Doc 2].",
            ["[Doc 1]", "[Doc 2]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Apache Arrow defines a language-independent columnar in-memory format enabling zero-copy IPC.",
                ),
            ],
            "What advantage does Apache Arrow's in-memory layout provide?",
            "Apache Arrow provides a standardized columnar memory format for zero-copy data sharing [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Cosine annealing schedules smoothly decay the learning rate from lr_max down to lr_min following half a cosine wave.",
                ),
            ],
            "How does a cosine annealing learning rate schedule adjust step sizes?",
            "Cosine annealing smoothly lowers the learning rate along a half-cosine curve from lr_max to lr_min [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "PostgreSQL MVCC preserves old row tuple versions so readers never block writers and writers never block readers.",
                ),
            ],
            "How does PostgreSQL MVCC avoid read-write lock contention?",
            "PostgreSQL MVCC keeps multiple row versions so concurrent readers and writers do not block each other [Doc 1].",
            ["[Doc 1]"],
            False,
        ),
        # 5 Unanswerable context examples (require explicit abstention)
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "SQLite stores an entire database inside a single cross-platform disk file.",
                ),
            ],
            "What is the default TCP port of a ClickHouse HTTP server?",
            f"{ABSTAIN_TOKEN}: The provided documents do not specify the ClickHouse HTTP port.",
            [],
            True,
        ),
        _make_qa_item(
            [
                ("[Doc 1]", "Pytest discovers test functions prefixed with test_ automatically."),
            ],
            "How many tensor cores does an NVIDIA B200 GPU contain?",
            f"{ABSTAIN_TOKEN}: The retrieved context does not contain NVIDIA B200 specifications.",
            [],
            True,
        ),
        _make_qa_item(
            [
                ("[Doc 1]", "Ruff is a fast Python linter and formatter written in Rust."),
            ],
            "What is the maximum payload size allowed by AWS Lambda asynchronous invocations?",
            f"{ABSTAIN_TOKEN}: AWS Lambda payload limits are absent from the context.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Pydantic v2 delegates core validation to the pydantic-core Rust crate.",
                ),
            ],
            "Which consensus algorithm does Apache ZooKeeper implement?",
            f"{ABSTAIN_TOKEN}: The context does not mention Apache ZooKeeper.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Nginx uses an event-driven asynchronous worker loop for HTTP connections.",
                ),
            ],
            "What is the block size of ext4 filesystems on Ubuntu 24.04?",
            f"{ABSTAIN_TOKEN}: Filesystem block size information is not present in the context.",
            [],
            True,
        ),
        # 5 Tricky distractor examples (premise contradicted by context -> require abstention)
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Dropout randomly zeros activations during training only and is disabled at evaluation time.",
                ),
            ],
            "Why does Dropout remain active during inference to improve test accuracy?",
            f"{ABSTAIN_TOKEN}: The context states Dropout is disabled during evaluation, contradicting the premise.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Gradient accumulation sums gradients over K micro-batches before calling optimizer.step() once.",
                ),
            ],
            "Why does gradient accumulation reset optimizer weights to zero after every micro-batch?",
            f"{ABSTAIN_TOKEN}: The context specifies gradients are summed across K micro-batches before stepping, not reset to zero.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "BPE tokenizers merge the most frequent adjacent symbol pairs iteratively from training text.",
                ),
            ],
            "How does BPE split text strictly on whitespace without learning subword merges?",
            f"{ABSTAIN_TOKEN}: The context contradicts this premise because BPE iteratively learns subword symbol merges.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "Cross-entropy loss expects unnormalized raw logits when using PyTorch F.cross_entropy.",
                ),
            ],
            "Why must probabilities from softmax be passed directly into F.cross_entropy?",
            f"{ABSTAIN_TOKEN}: F.cross_entropy expects unnormalized raw logits, contradicting the question premise.",
            [],
            True,
        ),
        _make_qa_item(
            [
                (
                    "[Doc 1]",
                    "HNSW builds a hierarchical multi-layer proximity graph for sub-linear approximate vector search.",
                ),
            ],
            "Why does HNSW perform an exhaustive O(N) brute-force scan across every vector?",
            f"{ABSTAIN_TOKEN}: HNSW uses a hierarchical graph for sub-linear search rather than an exhaustive O(N) scan.",
            [],
            True,
        ),
    ]
    return [base_examples[i % len(base_examples)] for i in range(num_examples)]


def build_supervised_batch(
    tokenizer: PreTrainedTokenizerBase,
    batch_items: list[dict[str, str]],
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize (prompt, target) pairs with prompt tokens and padding masked to -100 in labels."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_tok = tokenizer.eos_token or ""

    seq_ids_list: list[list[int]] = []
    label_list: list[list[int]] = []

    for item in batch_items:
        prompt_text = item["prompt"]
        full_text = f"{prompt_text} {item['target']}{eos_tok}"

        prompt_ids: list[int] = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        full_ids: list[int] = list(
            tokenizer(full_text, truncation=True, max_length=max_seq_len)["input_ids"]
        )
        if not full_ids:
            full_ids = [pad_id]

        # Ensure at least one answer token remains unmasked for loss computation
        mask_len = min(len(prompt_ids), max(0, len(full_ids) - 1))
        labels = ([-100] * mask_len) + full_ids[mask_len:]
        seq_ids_list.append(full_ids)
        label_list.append(labels)

    batch_max_len = max(len(s) for s in seq_ids_list)
    padded_ids: list[list[int]] = []
    padded_masks: list[list[int]] = []
    padded_labels: list[list[int]] = []

    for ids, lbls in zip(seq_ids_list, label_list, strict=True):
        pad_len = batch_max_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad_len)
        padded_masks.append([1] * len(ids) + [0] * pad_len)
        padded_labels.append(lbls + [-100] * pad_len)

    return (
        torch.tensor(padded_ids, dtype=torch.long),
        torch.tensor(padded_masks, dtype=torch.long),
        torch.tensor(padded_labels, dtype=torch.long),
    )


def _load_tokenizer_and_base_model(
    cfg: QLoRATrainingConfig,
) -> tuple[PreTrainedTokenizerBase, Any, str, str]:
    """Load target base model (4-bit NF4 on CUDA or FP32 fallback on CPU)."""
    has_cuda = torch.cuda.is_available()

    if cfg.dry_run or not has_cuda:
        target_id = "EleutherAI/pythia-70m" if cfg.dry_run else cfg.model_id
        try:
            from huggingface_hub import snapshot_download

            try:
                load_src = snapshot_download(target_id, local_files_only=True)
            except Exception:
                load_src = target_id
            tokenizer = AutoTokenizer.from_pretrained(load_src)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(load_src, dtype=torch.float32)
            return tokenizer, model, target_id, "fp32_cpu"
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Hugging Face model hub unreachable (%s). Using offline fallback model.", exc
            )
            tokenizer = _build_offline_tokenizer()
            tiny_cfg = GPTNeoXConfig(
                vocab_size=tokenizer.vocab_size,
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=128,
            )
            offline_model = GPTNeoXForCausalLM(tiny_cfg)
            return tokenizer, offline_model, "offline-tiny-gptneox", "fp32_cpu_offline"

    # CUDA GPU Mode: QLoRA 4-bit NormalFloat (NF4) with Double Quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    return tokenizer, model, cfg.model_id, "nf4_4bit_cuda"


def _build_offline_tokenizer() -> PreTrainedTokenizerBase:
    """Construct minimal offline tokenizer when Hugging Face hub is unreachable."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    sample_texts = build_grounded_citation_dataset(24)
    for item in sample_texts:
        for tok in (item["prompt"] + " " + item["target"]).split():
            if tok not in vocab:
                vocab[tok] = len(vocab)

    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    return fast_tok


def _infer_lora_target_modules(model: Any) -> list[str]:
    """Inspect and detect linear target projections for LoRA adapters."""
    linear_names = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }
    qwen_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    matched_qwen = [t for t in qwen_targets if t in linear_names]
    if matched_qwen:
        return matched_qwen
    if "query_key_value" in linear_names:
        return ["query_key_value", "dense"]
    return sorted(linear_names)[:2]


def _resolve_input_device(model: Any) -> torch.device:
    """Resolve input device from embedding weights when available (safe under device_map)."""
    if hasattr(model, "get_input_embeddings"):
        try:
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
                return torch.device(emb.weight.device)
        except Exception:  # noqa: BLE001, S110
            pass
    return torch.device(next(model.parameters()).device)


def run_qlora_training(cfg: QLoRATrainingConfig) -> dict[str, Any]:
    """Execute PEFT LoRA / QLoRA training loop with prompt masking and gradient accumulation."""
    torch.manual_seed(cfg.seed)
    t_start = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model, resolved_model_id, quant_mode = _load_tokenizer_and_base_model(cfg)
    target_modules = _infer_lora_target_modules(base_model)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    if hasattr(peft_model, "config"):
        peft_model.config.use_cache = False
    if (
        quant_mode == "nf4_4bit_cuda" or getattr(peft_model, "is_gradient_checkpointing", False)
    ) and hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    trainable_params, total_params = peft_model.get_nb_trainable_parameters()

    dataset = build_grounded_citation_dataset(num_examples=24)
    num_steps = 12 if cfg.dry_run else cfg.num_steps
    accum_steps = max(1, cfg.grad_accum_steps)

    device = _resolve_input_device(peft_model)
    trainable_param_list = [p for p in peft_model.parameters() if p.requires_grad]
    if not trainable_param_list:
        raise RuntimeError(
            "No trainable LoRA parameters found on peft_model "
            f"(target_modules={target_modules}, quant_mode={quant_mode})."
        )
    optimizer = torch.optim.AdamW(trainable_param_list, lr=cfg.learning_rate)

    peft_model.train()
    optimizer.zero_grad()
    loss_history: list[dict[str, Any]] = []

    for step_idx in range(1, num_steps + 1):
        batch_items = [
            dataset[((step_idx - 1) * cfg.batch_size + j) % len(dataset)]
            for j in range(cfg.batch_size)
        ]
        input_ids, attention_mask, labels = build_supervised_batch(
            tokenizer=tokenizer,
            batch_items=batch_items,
            max_seq_len=cfg.max_seq_len,
        )
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        with torch.enable_grad():
            outputs = peft_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            raw_loss = outputs.loss
            if raw_loss is None or not raw_loss.requires_grad:
                unmasked_tokens = int((labels != -100).sum().item())
                raise RuntimeError(
                    "QLoRA training loss is detached from autograd graph before backward(): "
                    f"step={step_idx}, grad_enabled={torch.is_grad_enabled()}, "
                    f"training={peft_model.training}, "
                    f"use_cache={getattr(peft_model.config, 'use_cache', None)}, "
                    f"trainable_params={trainable_params}, "
                    f"unmasked_label_tokens={unmasked_tokens}, "
                    f"loss_requires_grad={getattr(raw_loss, 'requires_grad', None)}, "
                    f"loss_grad_fn={getattr(raw_loss, 'grad_fn', None)}."
                )
            scaled_loss = raw_loss / float(accum_steps)
            scaled_loss.backward()

        if step_idx % accum_steps == 0 or step_idx == num_steps:
            torch.nn.utils.clip_grad_norm_(trainable_param_list, 1.0)
            optimizer.step()
            optimizer.zero_grad()

        loss_val = round(float(raw_loss.detach().cpu().item()), 5)
        loss_history.append({"step": step_idx, "loss": loss_val})
        if step_idx == 1 or step_idx % 10 == 0 or step_idx == num_steps:
            logger.info("Step %d/%d | loss=%.5f", step_idx, num_steps, loss_val)

    # Save trained LoRA adapters, tokenizer, and training run metadata
    adapter_dir = cfg.output_dir / "adapter"
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    summary: dict[str, Any] = {
        "base_model_id": resolved_model_id,
        "quantization": quant_mode,
        "dry_run": cfg.dry_run,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "learning_rate": cfg.learning_rate,
        "batch_size": cfg.batch_size,
        "grad_accum_steps": accum_steps,
        "target_modules": target_modules,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 3),
        "num_steps": num_steps,
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "elapsed_seconds": elapsed_sec,
        "adapter_dir": str(adapter_dir),
    }

    log_file = cfg.output_dir / "training_log.json"
    log_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("LoRA adapter and logs saved to %s (%.2f s)", cfg.output_dir, elapsed_sec)
    return summary


def _resolve_adapter_dir(adapter_dir: Path | str) -> Path:
    """Resolve PEFT adapter directory whether given the parent output dir or .../adapter."""
    path = Path(adapter_dir)
    nested_adapter = path / "adapter"
    if nested_adapter.is_dir() and not (path / "adapter_config.json").is_file():
        return nested_adapter
    return path


class QLoRAAdapter:
    """Standardized inference adapter for the factuality evaluation suite."""

    def __init__(
        self,
        model: PreTrainedModel | PeftModel,
        tokenizer: PreTrainedTokenizerBase,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()

    @classmethod
    def load(
        cls,
        adapter_dir: Path | str,
        base_model_id: str | None = None,
        load_in_4bit: bool = True,
    ) -> QLoRAAdapter:
        """Load a saved LoRA adapter along with its base model."""
        adapter_path = _resolve_adapter_dir(adapter_dir)
        parent_log = adapter_path.parent / "training_log.json"
        if base_model_id is None and parent_log.is_file():
            meta = json.loads(parent_log.read_text(encoding="utf-8"))
            base_model_id = str(meta.get("base_model_id"))

        if base_model_id == "offline-tiny-gptneox":
            tokenizer = _build_offline_tokenizer()
            tiny_cfg = GPTNeoXConfig(
                vocab_size=tokenizer.vocab_size,
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=128,
            )
            base_model: Any = GPTNeoXForCausalLM(tiny_cfg)
        else:
            assert base_model_id is not None
            from huggingface_hub import snapshot_download

            try:
                load_src = snapshot_download(base_model_id, local_files_only=True)
            except Exception:
                load_src = base_model_id
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
            except Exception:  # noqa: BLE001
                tokenizer = AutoTokenizer.from_pretrained(load_src)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            if load_in_4bit and torch.cuda.is_available():
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    load_src, quantization_config=bnb_cfg, device_map="auto"
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(load_src, dtype=torch.float32)

        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
        if hasattr(peft_model, "config"):
            peft_model.config.use_cache = True
        return cls(model=peft_model, tokenizer=tokenizer)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 96) -> GroundedGenerationOutput:
        """Generate response and parse to standardized {answer, citations, abstained} schema."""
        device = _resolve_input_device(self.model)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        model_any: Any = self.model
        output_ids = model_any.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Attempt structured JSON parsing from generation output
        try:
            start_b = raw_text.find("{")
            end_b = raw_text.rfind("}")
            if start_b != -1 and end_b != -1 and end_b > start_b:
                parsed = json.loads(raw_text[start_b : end_b + 1])
                return GroundedGenerationOutput.model_validate(parsed)
        except Exception:  # noqa: BLE001, S110
            pass

        # Deterministic regex-based fallback normalization
        found_cites = list(dict.fromkeys(CITATION_RE.findall(raw_text)))
        abstained = ABSTAIN_TOKEN in raw_text or len(raw_text) == 0
        return GroundedGenerationOutput(
            answer=raw_text if raw_text else f"{ABSTAIN_TOKEN}: Empty generation.",
            citations=[] if abstained else found_cites,
            abstained=abstained,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PEFT LoRA / QLoRA fine-tuning pipeline.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qlora_qwen25_cited_qa"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument(
        "--dry-run", action="store_true", help="Fast CPU mode (< 15s) for test validation."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = QLoRATrainingConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        num_steps=args.steps,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        dry_run=args.dry_run,
    )
    run_qlora_training(cfg)
