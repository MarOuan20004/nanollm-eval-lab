"""Fast unit tests for QLoRA CPU training pipeline and structured JSON inference output."""

from __future__ import annotations

from pathlib import Path

from nanollm.qlora_finetune import (
    GroundedGenerationOutput,
    QLoRAAdapter,
    QLoRATrainingConfig,
    run_qlora_training,
)


def test_qlora_dry_run_and_adapter_json_output(tmp_path: Path) -> None:
    """Validate PEFT LoRA training loop on CPU and {answer, citations, abstained} JSON contract."""
    out_dir = tmp_path / "qlora_dry"
    cfg = QLoRATrainingConfig(
        output_dir=out_dir,
        lora_r=16,
        lora_alpha=32,
        dry_run=True,
    )
    summary = run_qlora_training(cfg)

    assert summary["dry_run"] is True
    assert summary["lora_r"] == 16
    assert summary["lora_alpha"] == 32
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
