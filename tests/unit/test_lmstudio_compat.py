"""Exercise real SDK metadata decoding without running LM Studio."""

import pytest
from msgspec import ValidationError

from models.model_handling import _require_lmstudio


def test_model_formats_decode_without_relaxing_validation():
    sdk_models = _require_lmstudio()._sdk_models
    payload = {
        "type": "llm",
        "modelKey": "test-model",
        "format": "yuzu",
        "displayName": "Test model",
        "path": "test-model",
        "sizeBytes": 1,
        "vision": False,
        "trainedForToolUse": False,
        "maxContextLength": 4096,
        "identifier": "test-model",
        "instanceReference": "test-instance",
        "contextLength": 4096,
    }
    for model_type in (sdk_models.LlmInfo, sdk_models.LlmInstanceInfo):
        for model_format in (
            "yuzu",
            "gguf",
            "safetensors",
            "onnx",
            "ggml",
            "mlx_placeholder",
            "torch_safetensors",
        ):
            decoded = model_type._from_any_api_dict({**payload, "format": model_format})
            assert decoded.format == model_format
        with pytest.raises(ValidationError, match="Invalid enum value"):
            model_type._from_any_api_dict({**payload, "format": "unknown-format"})
        with pytest.raises(ValidationError, match="sizeBytes"):
            model_type._from_any_api_dict({**payload, "sizeBytes": "invalid"})
