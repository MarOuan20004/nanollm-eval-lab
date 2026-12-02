"""Fast unit tests for QLoRA CPU training pipeline, prompt masking, and JSON inference output."""

from __future__ import annotations

from pathlib import Path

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
