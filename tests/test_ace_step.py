"""
Unit tests for ACE-Step music generation integration.

These tests verify parameter validation and endpoint structure without
requiring the actual ACE-Step model or torch to be installed.
"""

import pytest
from unittest.mock import MagicMock
import sys
import os

# Mock torch before any imports that might need it
sys.modules['torch'] = MagicMock()
sys.modules['torch.cuda'] = MagicMock()

# Now we can import the ace_step module directly
import importlib.util
spec = importlib.util.spec_from_file_location(
    "ace_step",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "ace_step.py")
)
ace_step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ace_step)

MusicGenerationParams = ace_step.MusicGenerationParams
VALID_KEYS = ace_step.VALID_KEYS
select_lm_model_size = ace_step.select_lm_model_size
AceStepWrapper = ace_step.AceStepWrapper


class TestMusicGenerationParams:
    """Test parameter validation for music generation."""

    def test_valid_params(self):
        """Test that valid parameters are accepted."""
        params = MusicGenerationParams(
            prompt="calm piano music",
            duration_seconds=30.0,
            inference_steps=8,
        )
        assert params.prompt == "calm piano music"
        assert params.duration_seconds == 30.0

    def test_empty_prompt_rejected(self):
        """Test that empty prompt is rejected."""
        with pytest.raises(ValueError, match="prompt is required"):
            MusicGenerationParams(prompt="")

        with pytest.raises(ValueError, match="prompt is required"):
            MusicGenerationParams(prompt="   ")

    def test_prompt_too_long(self):
        """Test that overly long prompts are rejected."""
        with pytest.raises(ValueError, match="exceeds maximum length of 512"):
            MusicGenerationParams(prompt="x" * 513)

    def test_lyrics_too_long(self):
        """Test that overly long lyrics are rejected."""
        with pytest.raises(ValueError, match="exceeds maximum length of 4096"):
            MusicGenerationParams(prompt="test", lyrics="x" * 4097)

    def test_duration_bounds(self):
        """Test duration validation."""
        # Too short
        with pytest.raises(ValueError, match="duration_seconds must be between 10 and 600"):
            MusicGenerationParams(prompt="test", duration_seconds=5)

        # Too long
        with pytest.raises(ValueError, match="duration_seconds must be between 10 and 600"):
            MusicGenerationParams(prompt="test", duration_seconds=700)

        # Valid bounds
        MusicGenerationParams(prompt="test", duration_seconds=10)
        MusicGenerationParams(prompt="test", duration_seconds=600)

    def test_bpm_bounds(self):
        """Test BPM validation."""
        with pytest.raises(ValueError, match="bpm must be between 30 and 300"):
            MusicGenerationParams(prompt="test", bpm=20)

        with pytest.raises(ValueError, match="bpm must be between 30 and 300"):
            MusicGenerationParams(prompt="test", bpm=350)

        # Valid
        MusicGenerationParams(prompt="test", bpm=120)

    def test_invalid_key(self):
        """Test key validation."""
        with pytest.raises(ValueError, match="key_scale must be one of"):
            MusicGenerationParams(prompt="test", key_scale="X sharp")

        # Valid keys
        MusicGenerationParams(prompt="test", key_scale="C major")
        MusicGenerationParams(prompt="test", key_scale="A minor")

    def test_inference_steps_bounds(self):
        """Test inference steps validation."""
        with pytest.raises(ValueError, match="inference_steps must be between 4 and 100"):
            MusicGenerationParams(prompt="test", inference_steps=2)

        with pytest.raises(ValueError, match="inference_steps must be between 4 and 100"):
            MusicGenerationParams(prompt="test", inference_steps=150)

    def test_guidance_scale_bounds(self):
        """Test guidance scale validation."""
        with pytest.raises(ValueError, match="guidance_scale must be between 1.0 and 20.0"):
            MusicGenerationParams(prompt="test", guidance_scale=0.5)

        with pytest.raises(ValueError, match="guidance_scale must be between 1.0 and 20.0"):
            MusicGenerationParams(prompt="test", guidance_scale=25.0)


class TestValidKeys:
    """Test the VALID_KEYS constant."""

    def test_valid_keys_count(self):
        """Test that all expected keys are present."""
        # 12 notes * 2 (major/minor) = 24 keys
        assert len(VALID_KEYS) == 24

    def test_valid_keys_format(self):
        """Test key format."""
        for key in VALID_KEYS:
            parts = key.split()
            assert len(parts) == 2
            assert parts[1] in ("major", "minor")


class TestVramSelection:
    """Test VRAM-based model selection.

    Currently only the 1.7B model is available in ACE-Step/Ace-Step1.5,
    so select_lm_model_size always returns it regardless of VRAM.
    """

    def test_select_small_model_low_vram(self):
        """Test that low VRAM still selects 1.7B (only available model)."""
        assert select_lm_model_size(2.0) == "acestep-5Hz-lm-1.7B"
        assert select_lm_model_size(4.0) == "acestep-5Hz-lm-1.7B"

    def test_select_medium_model_mid_vram(self):
        """Test that medium VRAM selects 1.7B model."""
        assert select_lm_model_size(6.0) == "acestep-5Hz-lm-1.7B"
        assert select_lm_model_size(10.0) == "acestep-5Hz-lm-1.7B"

    def test_select_large_model_high_vram(self):
        """Test that high VRAM still selects 1.7B (only available model)."""
        assert select_lm_model_size(12.0) == "acestep-5Hz-lm-1.7B"
        assert select_lm_model_size(24.0) == "acestep-5Hz-lm-1.7B"


class TestAceStepWrapper:
    """Test the AceStepWrapper class."""

    def test_wrapper_init(self):
        """Test wrapper initialization."""
        wrapper = AceStepWrapper()
        assert wrapper.dit_handler is None
        assert wrapper.llm_handler is None
        assert wrapper.sample_rate == 48000
        assert wrapper.project_root is None
        assert wrapper.lm_model_name is None

    def test_generate_without_load_raises(self):
        """Test that generate() raises if model not loaded."""
        wrapper = AceStepWrapper()
        params = MusicGenerationParams(prompt="test music")

        with pytest.raises(RuntimeError, match="Model not loaded"):
            wrapper.generate(params)
