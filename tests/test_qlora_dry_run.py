"""Fast unit tests for QLoRA CPU training pipeline, prompt masking, and JSON inference output."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import Qwen2Config, Qwen2ForCausalLM

import nanollm.qlora_finetune as qlora_mod
from nanollm.qlora_finetune import (
    GroundedGenerationOutput,
    QLoRAAdapter,
    QLoRATrainingConfig,
    _build_offline_tokenizer,
    build_grounded_citation_dataset,
    build_supervised_batch,
    run_qlora_training,
)


def test_prompt_token_loss_masking() -> None:
    """Verify prompt tokens are masked to -100 while answer tokens remain supervised."""
    tok = _build_offline_tokenizer()
    items = build_grounded_citation_dataset(2)
    input_ids, attention_mask, labels = build_supervised_batch(tok, items, max_seq_len=256)
    assert input_ids.shape == attention_mask.shape == labels.shape

    for row_idx, item in enumerate(items):
        prompt_len = len(tok(item["prompt"], add_special_tokens=False)["input_ids"])
        # All prompt positions must be masked out
        assert (labels[row_idx, :prompt_len] == -100).all()
        # At least one non-padding answer token must be unmasked
        assert (labels[row_idx] != -100).any()


def test_qlora_dry_run_and_adapter_json_output(tmp_path: Path) -> None:
    """Validate PEFT LoRA training reduces loss on CPU and obeys JSON output contract."""
    out_dir = tmp_path / "qlora_dry"
    cfg = QLoRATrainingConfig(
        output_dir=out_dir,
        lora_r=16,
        lora_alpha=32,
        learning_rate=8e-4,
        grad_accum_steps=2,
        dry_run=True,
    )
    summary = run_qlora_training(cfg)

    assert summary["dry_run"] is True
    assert summary["quantization"].startswith("fp32_cpu")
    assert summary["lora_r"] == 16
    assert summary["lora_alpha"] == 32
    assert summary["final_loss"] < summary["initial_loss"], (
        f"Training failed to reduce loss: {summary['initial_loss']} -> {summary['final_loss']}"
    )
    assert (out_dir / "adapter").is_dir()
    assert (out_dir / "training_log.json").is_file()

    adapter = QLoRAAdapter.load(out_dir / "adapter", load_in_4bit=False)
    gen_out = adapter.generate(
        "Context:\n[Doc 1] Qdrant uses RRF fusion.\nQuestion: What does Qdrant use?\nAnswer (JSON):"
    )
    assert isinstance(gen_out, GroundedGenerationOutput)
    assert isinstance(gen_out.answer, str)
    assert isinstance(gen_out.citations, list)
    assert isinstance(gen_out.abstained, bool)

    # Also verify parent directory auto-resolves to .../adapter
    adapter_from_parent = QLoRAAdapter.load(out_dir, load_in_4bit=False)
    assert adapter_from_parent.model is not None


def test_qwen2_kbit_gradient_checkpointing_non_reentrant_backward() -> None:
    """Verify non-reentrant checkpointing keeps grad_fn intact even without embed forward hooks."""
    tok = _build_offline_tokenizer()
    cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base_model = Qwen2ForCausalLM(cfg)
    base_model.is_loaded_in_4bit = True
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    # Simulate a missing/bypassed input-embedding forward hook where legacy use_reentrant=True crashes
    peft_model.get_input_embeddings()._forward_hooks.clear()
    peft_model.train()

    items = build_grounded_citation_dataset(2)
    input_ids, attention_mask, labels = build_supervised_batch(tok, items, max_seq_len=128)
    outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss

    assert loss is not None
    assert loss.requires_grad is True
    assert loss.grad_fn is not None
    loss.backward()

    nonzero_lora_grads = sum(
        1
        for p in peft_model.parameters()
        if p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    )
    assert nonzero_lora_grads > 0


def test_run_qlora_training_survives_outer_no_grad_and_checkpointing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_qlora_training restores grad mode and succeeds with gradient checkpointing."""
    tok = _build_offline_tokenizer()
    qwen_cfg = Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    prepared_model = Qwen2ForCausalLM(qwen_cfg)
    prepared_model.is_loaded_in_4bit = True
    prepared_model.config.use_cache = False
    prepared_model = prepare_model_for_kbit_training(
        prepared_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    monkeypatch.setattr(
        qlora_mod,
        "_load_tokenizer_and_base_model",
        lambda _cfg: (tok, prepared_model, "tiny-qwen2-sim-nf4", "nf4_4bit_cuda"),
    )

    out_dir = tmp_path / "qlora_sim_nf4"
    train_cfg = QLoRATrainingConfig(
        model_id="tiny-qwen2-sim-nf4",
        output_dir=out_dir,
        lora_r=4,
        lora_alpha=8,
        learning_rate=5e-4,
        batch_size=2,
        grad_accum_steps=2,
        num_steps=4,
        dry_run=False,
    )

    with torch.no_grad():
        summary = run_qlora_training(train_cfg)

    assert summary["quantization"] == "nf4_4bit_cuda"
    assert summary["trainable_params"] > 0
    assert summary["num_steps"] == 4
    assert (out_dir / "adapter").is_dir()
    assert (out_dir / "training_log.json").is_file()
