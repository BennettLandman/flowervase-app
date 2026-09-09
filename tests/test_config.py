import pytest

from flowervase.config import Config, ConfigError


def test_defaults_load_with_no_data():
    config = Config.from_dict({})
    assert config.location.city == "Nashville"
    assert config.generation.model == "stabilityai/sdxl-turbo"
    assert config.generation.pipeline == "auto"
    assert config.generation.dtype == "auto"
    assert config.generation.attention_slicing is True
    assert config.generation.vae_tiling is True
    assert config.generation.cpu_offload == "none"
    assert config.generation.quantization == "none"
    assert config.display.mode == "fullscreen"


def test_overrides_are_applied():
    config = Config.from_dict(
        {
            "location": {"city": "Austin", "latitude": 30.27, "longitude": -97.74},
            "generation": {"device": "cpu", "width": 256, "height": 256},
        }
    )
    assert config.location.city == "Austin"
    assert config.generation.device == "cpu"
    assert config.generation.width == 256


def test_z_image_style_overrides_are_applied():
    config = Config.from_dict(
        {
            "generation": {
                "model": "Tongyi-MAI/Z-Image-Turbo",
                "pipeline": "z-image",
                "dtype": "bfloat16",
                "width": 768,
                "height": 1344,
                "num_inference_steps": 9,
            }
        }
    )
    assert config.generation.pipeline == "z-image"
    assert config.generation.dtype == "bfloat16"
    assert config.generation.num_inference_steps == 9


def test_invalid_device_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"device": "tpu"}})


def test_invalid_pipeline_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"pipeline": "unknown-pipeline"}})


def test_invalid_dtype_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"dtype": "int8"}})


def test_cpu_offload_override_is_applied():
    config = Config.from_dict({"generation": {"cpu_offload": "model"}})
    assert config.generation.cpu_offload == "model"


def test_invalid_cpu_offload_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"cpu_offload": "full"}})


def test_quantization_override_is_applied():
    config = Config.from_dict({"generation": {"pipeline": "z-image", "quantization": "4bit"}})
    assert config.generation.quantization == "4bit"


def test_invalid_quantization_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"pipeline": "z-image", "quantization": "2bit"}})


def test_quantization_requires_z_image_pipeline():
    with pytest.raises(ConfigError):
        Config.from_dict({"generation": {"pipeline": "auto", "quantization": "4bit"}})


def test_quantization_and_model_cpu_offload_can_combine():
    # Necessary in practice on a tight card - observed over-budget with
    # quantization alone on an 11GB GPU at 768x1344/9 steps.
    config = Config.from_dict(
        {"generation": {"pipeline": "z-image", "quantization": "4bit", "cpu_offload": "model"}}
    )
    assert config.generation.quantization == "4bit"
    assert config.generation.cpu_offload == "model"


def test_quantization_and_sequential_cpu_offload_cannot_combine():
    with pytest.raises(ConfigError):
        Config.from_dict(
            {"generation": {"pipeline": "z-image", "quantization": "4bit", "cpu_offload": "sequential"}}
        )


def test_sdxl_lightning_accepts_a_valid_step_count():
    config = Config.from_dict(
        {
            "generation": {
                "model": "stabilityai/stable-diffusion-xl-base-1.0",
                "pipeline": "sdxl-lightning",
                "num_inference_steps": 4,
                "guidance_scale": 0.0,
            }
        }
    )
    assert config.generation.pipeline == "sdxl-lightning"
    assert config.generation.num_inference_steps == 4


def test_sdxl_lightning_rejects_an_unpublished_step_count():
    with pytest.raises(ConfigError):
        Config.from_dict(
            {"generation": {"pipeline": "sdxl-lightning", "num_inference_steps": 5, "guidance_scale": 0.0}}
        )


def test_sdxl_lightning_requires_zero_guidance_scale():
    with pytest.raises(ConfigError):
        Config.from_dict(
            {"generation": {"pipeline": "sdxl-lightning", "num_inference_steps": 4, "guidance_scale": 7.5}}
        )


def test_invalid_display_mode_raises():
    with pytest.raises(ConfigError):
        Config.from_dict({"display": {"mode": "holographic"}})


def test_missing_file_raises_helpful_error(tmp_path):
    missing = tmp_path / "does-not-exist.toml"
    with pytest.raises(ConfigError, match="not found"):
        Config.load(missing)


def test_example_config_parses(tmp_path):
    # The template shipped for `flowervase init` must itself be valid.
    from importlib import resources

    template = resources.files("flowervase.templates").joinpath("config.example.toml").read_text()
    example_path = tmp_path / "config.toml"
    example_path.write_text(template)
    config = Config.load(example_path)
    assert config.location.city == "Nashville"
    assert config.generation.pipeline == "auto"
