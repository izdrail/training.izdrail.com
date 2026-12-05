import pytest

from hf_trainer.estimate import (
    estimate_memory, estimate_parameters, get_preset, preset_names, validate_job,
)


def test_presets_offer_three_choices():
    assert preset_names() == ["quick", "balanced", "quality"]
    quick = get_preset("quick")
    assert quick["epochs"] == 1 and quick["max_steps_cap"] == 60
    assert get_preset("balanced")["name"] == "balanced"


def test_unknown_preset_rejected():
    with pytest.raises(KeyError):
        get_preset("extreme")


def test_estimate_parameters_from_explicit_count():
    assert estimate_parameters({"num_parameters": 123}) == 123


def test_estimate_parameters_decoder_heuristic():
    config = {"hidden_size": 768, "num_hidden_layers": 12, "vocab_size": 50257}
    params = estimate_parameters(config)
    assert 80_000_000 < params < 200_000_000  # GPT-2-small-ish magnitude


def test_estimate_parameters_unknown_config():
    assert estimate_parameters({"model_type": "mystery"}) == 0


def test_memory_estimate_lora_fits_small_model():
    estimate = estimate_memory(
        parameters=124_000_000, method="lora", precision="fp16",
        max_seq_length=512, batch_size=1, available_vram_mb=8192,
    )
    assert estimate.fits
    assert estimate.total_mb < 8192
    assert estimate.to_dict()["is_estimate"] is True


def test_memory_estimate_full_training_rejects_big_model_on_small_gpu():
    estimate = estimate_memory(
        parameters=7_000_000_000, method="full", precision="fp16",
        max_seq_length=2048, batch_size=4, available_vram_mb=8192,
    )
    assert not estimate.fits
    assert any("exceeds" in n for n in estimate.notes)


def test_memory_estimate_qlora_shrinks_base():
    lora = estimate_memory(7_000_000_000, "lora", "fp16", 1024, 2, 24_000)
    qlora = estimate_memory(7_000_000_000, "qlora", "fp16", 1024, 2, 24_000)
    assert qlora.base_model_mb < lora.base_model_mb / 3


def test_memory_estimate_unknown_params():
    estimate = estimate_memory(0, "lora", "fp16", 512, 1, 8192)
    assert not estimate.fits
    assert any("unknown" in n for n in estimate.notes)


def _job(**overrides):
    job = {
        "job_id": "j1", "model": "org/model", "dataset_path": "/tmp/d.jsonl",
        "method": "lora", "preset": "quick", "output_dir": "/tmp/out",
    }
    job.update(overrides)
    return job


def test_validate_job_ok():
    result = validate_job(_job(), {"gpus": [{"vram_mb": 8192}]}, None)
    assert result["ok"]


def test_validate_job_missing_fields():
    result = validate_job({"job_id": "x"}, {"gpus": []}, None)
    assert not result["ok"]
    assert any("missing field" in e for e in result["errors"])


def test_validate_job_bad_method_and_preset():
    result = validate_job(_job(method="magic", preset="extreme"), {"gpus": []}, None)
    assert not result["ok"]
    assert any("unknown method" in e for e in result["errors"])
    assert any("unknown preset" in e for e in result["errors"])


def test_validate_job_qlora_requires_gpu():
    result = validate_job(_job(method="qlora"), {"gpus": []}, None)
    assert not result["ok"]
    assert any("CUDA" in e for e in result["errors"])


def test_validate_job_cpu_warns():
    result = validate_job(_job(), {"gpus": []}, None)
    assert result["ok"]
    assert any("CPU" in w for w in result["warnings"])
