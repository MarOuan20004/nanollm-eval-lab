#!/usr/bin/env python3
"""Reproducible PEFT QLoRA 4-bit NF4 fine-tuning pipeline and structured JSON inference adapter.

Execution modes:
1. GPU mode (default): Qwen/Qwen2.5-1.5B with bitsandbytes NF4 and double quantization (r=16, alpha=32).
2. CPU dry-run mode (--dry-run): EleutherAI/pythia-70m in FP32 with PEFT LoRA (r=16, alpha=32) in < 2 min.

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
    """Hyperparameters for QLoRA 4-bit NF4 fine-tuning."""

    model_id: str = "Qwen/Qwen2.5-1.5B"
    output_dir: Path = Path("artifacts/qlora_qwen25_cited_qa")
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_seq_len: int = 384
    batch_size: int = 2
    grad_accum_steps: int = 4
    learning_rate: float = 2e-4
    num_steps: int = 60
    dry_run: bool = False


def build_grounded_citation_dataset(num_examples: int = 24) -> list[dict[str, str]]:
    """Build instruction-tuning dataset for grounded cited answering and abstention."""
    base_examples = [
        {
            "prompt": (
                "Context:\n"
                "[Doc 1] Qdrant supports native hybrid search via Prefetch combining dense HNSW "
                "vectors and sparse Qdrant/bm25 vectors fused by Reciprocal Rank Fusion (RRF).\n"
                "[Doc 2] FastAPI validates JSON schemas using Pydantic v2.\n\n"
                "Question: How does Qdrant combine dense and sparse retrieval?\n"
                "Answer (JSON):"
            ),
            "target": json.dumps(
                {
                    "answer": (
                        "Qdrant combines dense HNSW vectors and sparse BM25 vectors natively "
                        "using the Prefetch API and Reciprocal Rank Fusion (RRF) [Doc 1]."
                    ),
                    "citations": ["[Doc 1]"],
                    "abstained": False,
                },
                ensure_ascii=False,
            ),
        },
        {
            "prompt": (
                "Context:\n"
                "[Doc 1] ONNX Runtime INT8 dynamic quantization converts linear weights to QInt8 "
                "and executes MatMulInteger kernels on CPU.\n"
                "[Doc 2] Length-sorted batching reduces padding overhead.\n\n"
                "Question: How does INT8 quantization accelerate Cross-Encoder inference on CPU?\n"
                "Answer (JSON):"
            ),
            "target": json.dumps(
                {
                    "answer": (
                        "INT8 dynamic quantization stores linear weights in QInt8 and uses "
                        "MatMulInteger CPU kernels [Doc 1], while length-sorted batching minimizes "
                        "redundant padding [Doc 2]."
                    ),
                    "citations": ["[Doc 1]", "[Doc 2]"],
                    "abstained": False,
                },
                ensure_ascii=False,
            ),
        },
        {
            "prompt": (
                "Context:\n"
                "[Doc 1] The supply chain guardrail blocks orders above 5000 EUR.\n\n"
                "Question: What is the GPU memory bandwidth of an NVIDIA H100?\n"
                "Answer (JSON):"
            ),
            "target": json.dumps(
                {
                    "answer": f"{ABSTAIN_TOKEN}: The provided context does not mention NVIDIA H100.",
                    "citations": [],
                    "abstained": True,
                },
                ensure_ascii=False,
            ),
        },
    ]
    return [base_examples[i % len(base_examples)] for i in range(num_examples)]


def _load_tokenizer_and_base_model(
    cfg: QLoRATrainingConfig,
) -> tuple[PreTrainedTokenizerBase, Any, str]:
    """Load target base model (4-bit NF4 on CUDA or FP32 fallback for CPU dry-run)."""
    has_cuda = torch.cuda.is_available()

    if cfg.dry_run or not has_cuda:
        toy_id = "EleutherAI/pythia-70m" if cfg.dry_run else cfg.model_id
        try:
            tokenizer = AutoTokenizer.from_pretrained(toy_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(toy_id, dtype=torch.float32)
            return tokenizer, model, toy_id
        except Exception as exc:  # noqa: BLE001
            # Offline fallback for environments without internet access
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
            return tokenizer, offline_model, "offline-tiny-gptneox"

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
    model = prepare_model_for_kbit_training(model)
    return tokenizer, model, cfg.model_id


def _build_offline_tokenizer() -> PreTrainedTokenizerBase:
    """Construct minimal offline tokenizer when Hugging Face hub is unreachable."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    sample_texts = build_grounded_citation_dataset(6)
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


def _infer_lora_target_modules(model: PreTrainedModel) -> list[str]:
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


def run_qlora_training(cfg: QLoRATrainingConfig) -> dict[str, Any]:
    """Execute PEFT LoRA training loop, save trained adapters and loss logs."""
    t_start = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model, resolved_model_id = _load_tokenizer_and_base_model(cfg)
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
    trainable_params, total_params = peft_model.get_nb_trainable_parameters()

    num_examples = 6 if cfg.dry_run else 64
    num_steps = 3 if cfg.dry_run else cfg.num_steps
    dataset = build_grounded_citation_dataset(num_examples=num_examples)

    device = next(peft_model.parameters()).device
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
    )

    peft_model.train()
    loss_history: list[dict[str, Any]] = []

    for step_idx in range(1, num_steps + 1):
        batch_items = [
            dataset[(step_idx * cfg.batch_size + j) % len(dataset)] for j in range(cfg.batch_size)
        ]
        full_texts = [f"{it['prompt']} {it['target']}{tokenizer.eos_token}" for it in batch_items]
        enc = tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=cfg.max_seq_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        loss_val = round(float(loss.detach().cpu().item()), 5)
        loss_history.append({"step": step_idx, "loss": loss_val})
        logger.info("Step %d/%d | loss=%.5f", step_idx, num_steps, loss_val)

    # Save trained LoRA adapters, tokenizer, and training run metadata
    adapter_dir = cfg.output_dir / "adapter"
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    summary: dict[str, Any] = {
        "base_model_id": resolved_model_id,
        "dry_run": cfg.dry_run,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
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
        adapter_path = Path(adapter_dir)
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
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
            except Exception:  # noqa: BLE001
                tokenizer = AutoTokenizer.from_pretrained(base_model_id)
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
                    base_model_id, quantization_config=bnb_cfg, device_map="auto"
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_id, dtype=torch.float32
                )

        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
        return cls(model=peft_model, tokenizer=tokenizer)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 96) -> GroundedGenerationOutput:
        """Generate response and parse to standardized {answer, citations, abstained} schema."""
        device = next(self.model.parameters()).device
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
    parser = argparse.ArgumentParser(description="QLoRA 4-bit NF4 fine-tuning pipeline.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qlora_qwen25_cited_qa"))
    parser.add_argument(
        "--dry-run", action="store_true", help="Fast CPU mode (< 2 min) for test validation."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = QLoRATrainingConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    run_qlora_training(cfg)
