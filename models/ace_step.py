"""
ACE-Step 1.5 wrapper for AI music generation from text prompts and lyrics.

This is a standalone wrapper (not using @register_model / BaseModel) because
ACE-Step has a different interface: text-to-audio generation, not image processing.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Valid musical keys (matching ACE-Step's expected format)
VALID_KEYS = [
    "C major", "C minor", "C# major", "C# minor",
    "D major", "D minor", "D# major", "D# minor",
    "E major", "E minor",
    "F major", "F minor", "F# major", "F# minor",
    "G major", "G minor", "G# major", "G# minor",
    "A major", "A minor", "A# major", "A# minor",
    "B major", "B minor",
]


@dataclass
class MusicGenerationParams:
    """Validated parameters for music generation."""

    prompt: str
    lyrics: str = ""
    instrumental: bool = False
    duration_seconds: float = 30.0
    bpm: Optional[int] = None
    key_scale: Optional[str] = None
    inference_steps: int = 8
    guidance_scale: float = 7.0
    seed: int = -1

    def __post_init__(self):
        """Validate parameters after initialization."""
        # Prompt validation
        if not self.prompt or not self.prompt.strip():
            raise ValueError("prompt is required and cannot be empty")
        if len(self.prompt) > 512:
            raise ValueError(f"prompt exceeds maximum length of 512 characters (got {len(self.prompt)})")

        # Lyrics validation
        if len(self.lyrics) > 4096:
            raise ValueError(f"lyrics exceeds maximum length of 4096 characters (got {len(self.lyrics)})")

        # Duration validation
        if not (10 <= self.duration_seconds <= 600):
            raise ValueError(f"duration_seconds must be between 10 and 600 (got {self.duration_seconds})")

        # BPM validation
        if self.bpm is not None and not (30 <= self.bpm <= 300):
            raise ValueError(f"bpm must be between 30 and 300 (got {self.bpm})")

        # Key validation
        if self.key_scale is not None and self.key_scale not in VALID_KEYS:
            raise ValueError(f"key_scale must be one of {VALID_KEYS} (got '{self.key_scale}')")

        # Inference steps validation
        if not (4 <= self.inference_steps <= 100):
            raise ValueError(f"inference_steps must be between 4 and 100 (got {self.inference_steps})")

        # Guidance scale validation
        if not (1.0 <= self.guidance_scale <= 20.0):
            raise ValueError(f"guidance_scale must be between 1.0 and 20.0 (got {self.guidance_scale})")


def get_available_vram_gb() -> float:
    """Get available GPU VRAM in GB."""
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            total_mem = torch.cuda.get_device_properties(device).total_memory
            allocated = torch.cuda.memory_allocated(device)
            available = (total_mem - allocated) / (1024**3)
            return available
        return 0.0
    except Exception as e:
        logger.warning(f"Could not get VRAM info: {e}")
        return 0.0


def select_lm_model_size(available_vram_gb: float) -> str:
    """Select appropriate LM model size based on available VRAM."""
    # Only 1.7B is available in the ACE-Step/Ace-Step1.5 repo
    # The model works well across different VRAM sizes
    return "acestep-5Hz-lm-1.7B"


def find_acestep_root() -> str:
    """Find the ACE-Step model weights directory (from HuggingFace cache)."""
    try:
        from huggingface_hub import snapshot_download
        # Download/find the ACE-Step weights in HF cache
        # This returns the path to the cached snapshot
        cache_dir = snapshot_download(
            "ACE-Step/Ace-Step1.5",
            local_files_only=True,  # Don't download, just find cached
        )
        logger.info(f"Found ACE-Step weights at: {cache_dir}")
        return cache_dir
    except Exception as e:
        logger.warning(f"Could not find cached weights: {e}, trying to download...")
        try:
            from huggingface_hub import snapshot_download
            cache_dir = snapshot_download("ACE-Step/Ace-Step1.5")
            return cache_dir
        except Exception as e2:
            logger.error(f"Failed to download ACE-Step weights: {e2}")
            # Fall back to common locations
            for path in ["/app/ACE-Step-1.5", "/opt/acestep", os.path.expanduser("~/.cache/acestep")]:
                if os.path.exists(path):
                    return path
            raise RuntimeError("Could not find ACE-Step model weights")


class AceStepWrapper:
    """Wrapper around ACE-Step for generating music from text prompts."""

    def __init__(self):
        self.dit_handler = None
        self.llm_handler = None
        self.device = None
        self.sample_rate = 48000
        self.lm_model_name = None
        self.project_root = None
        self._temp_dir = None

    def load(self):
        """Load the ACE-Step model handlers."""
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"ACE-Step will use device: {self.device}")

            # Find ACE-Step weights (from HuggingFace cache)
            self.project_root = find_acestep_root()
            # The HF cache directory IS the checkpoint directory (contains acestep-v15-turbo/, acestep-5Hz-lm-1.7B/, etc.)
            checkpoint_dir = self.project_root
            logger.info(f"ACE-Step checkpoint directory: {checkpoint_dir}")

            # List available models in checkpoint dir
            if os.path.exists(checkpoint_dir):
                contents = os.listdir(checkpoint_dir)
                logger.info(f"Checkpoint contents: {contents}")

            # Select LM model based on available VRAM
            available_vram = get_available_vram_gb()
            self.lm_model_name = select_lm_model_size(available_vram)
            logger.info(f"Available VRAM: {available_vram:.1f}GB, selecting LM model: {self.lm_model_name}")

            # Verify LM model exists
            lm_model_path = os.path.join(checkpoint_dir, self.lm_model_name)
            if not os.path.exists(lm_model_path):
                raise RuntimeError(f"LM model not found at {lm_model_path}")

            # Import ACE-Step handlers
            from acestep.handler import AceStepHandler
            from acestep.llm_inference import LLMHandler

            # Initialize DiT handler
            logger.info("Initializing DiT handler...")
            self.dit_handler = AceStepHandler()
            # Use the full path to the turbo config
            dit_config_path = os.path.join(checkpoint_dir, "acestep-v15-turbo")
            status, success = self.dit_handler.initialize_service(
                project_root=checkpoint_dir,
                config_path=dit_config_path,
                device=self.device,
                offload_to_cpu=False,
            )
            if not success:
                raise RuntimeError(f"Failed to initialize DiT handler: {status}")
            logger.info(f"DiT handler initialized: {status}")

            # Initialize LLM handler
            logger.info(f"Initializing LLM handler ({self.lm_model_name})...")
            self.llm_handler = LLMHandler()
            status, success = self.llm_handler.initialize(
                checkpoint_dir=checkpoint_dir,
                lm_model_path=self.lm_model_name,
                backend="pt",  # Use PyTorch backend (vllm may not be available)
                device=self.device,
                offload_to_cpu=False,
            )
            if not success:
                raise RuntimeError(f"Failed to initialize LLM handler: {status}")
            logger.info(f"LLM handler initialized: {status}")

            # Create temp directory for outputs
            self._temp_dir = tempfile.mkdtemp(prefix="acestep_")
            logger.info("ACE-Step model loaded successfully")

        except ImportError as e:
            logger.error(
                f"ACE-Step not installed: {e}. "
                "Install with: pip install ace-step>=1.5.0"
            )
            raise
        except Exception as e:
            logger.error(f"Failed to load ACE-Step model: {e}")
            raise

    def generate(
        self,
        params: MusicGenerationParams,
        output_format: str = "mp3",
    ) -> Tuple[bytes, dict]:
        """
        Generate music from text prompt.

        Args:
            params: Validated generation parameters
            output_format: Output audio format (mp3, wav, flac)

        Returns:
            Tuple of (audio_bytes, metadata_dict)
        """
        if self.dit_handler is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        import torch
        from acestep.inference import generate_music, GenerationParams, GenerationConfig

        # Handle seed
        if params.seed < 0:
            seed = torch.randint(0, 2**31 - 1, (1,)).item()
        else:
            seed = params.seed

        # Build generation params (using ACE-Step's dataclass)
        gen_params = GenerationParams(
            caption=params.prompt,
            lyrics=params.lyrics if not params.instrumental else "",
            instrumental=params.instrumental,
            bpm=params.bpm,
            keyscale=params.key_scale or "",  # ACE-Step uses 'keyscale' not 'key_scale'
            duration=params.duration_seconds,
            inference_steps=params.inference_steps,
            guidance_scale=params.guidance_scale,
            seed=seed,
            task_type="text2music",
            thinking=True,  # Enable LLM-based generation
        )

        gen_config = GenerationConfig(
            batch_size=1,
            use_random_seed=False,  # We set seed explicitly
            audio_format=output_format if output_format != "mp3" else "flac",  # ACE-Step may not support mp3 directly
        )

        logger.info(f"Generating music: prompt='{params.prompt[:50]}...', duration={params.duration_seconds}s, steps={params.inference_steps}")

        # Generate audio
        result = generate_music(
            dit_handler=self.dit_handler,
            llm_handler=self.llm_handler,
            params=gen_params,
            config=gen_config,
            save_dir=self._temp_dir,
        )

        if not result.success or not result.audios:
            error_msg = result.error or "Unknown error"
            raise RuntimeError(f"Music generation failed: {error_msg}")

        # Get the generated audio
        audio_info = result.audios[0]
        audio_path = audio_info.get("path")
        audio_tensor = audio_info.get("tensor")
        sample_rate = audio_info.get("sample_rate", self.sample_rate)

        # Read audio bytes
        if audio_path and os.path.exists(audio_path):
            audio_bytes = Path(audio_path).read_bytes()
            # Convert to mp3 if requested and source is not mp3
            if output_format == "mp3" and not audio_path.endswith(".mp3"):
                audio_bytes = self._convert_to_mp3(audio_path)
        elif audio_tensor is not None:
            audio_bytes = self._encode_audio(audio_tensor, output_format, sample_rate)
        else:
            raise RuntimeError("No audio path or tensor in generation result")

        # Calculate actual duration
        if audio_tensor is not None:
            actual_duration = audio_tensor.shape[-1] / sample_rate
        else:
            actual_duration = params.duration_seconds

        metadata = {
            "duration_seconds": round(actual_duration, 2),
            "sample_rate": sample_rate,
            "seed_used": seed,
            "lm_model": self.lm_model_name,
        }

        return audio_bytes, metadata

    def _convert_to_mp3(self, input_path: str) -> bytes:
        """Convert audio file to MP3 using ffmpeg."""
        import subprocess
        output_path = input_path.rsplit(".", 1)[0] + ".mp3"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", input_path, "-b:a", "192k", output_path],
                check=True,
                capture_output=True,
            )
            return Path(output_path).read_bytes()
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning(f"ffmpeg conversion failed: {e}, returning original format")
            return Path(input_path).read_bytes()

    def _encode_audio(self, audio_tensor, output_format: str, sample_rate: int) -> bytes:
        """Encode audio tensor to bytes in the specified format."""
        import numpy as np
        import soundfile as sf

        # Convert to numpy
        if hasattr(audio_tensor, 'cpu'):
            audio_array = audio_tensor.cpu().numpy()
        else:
            audio_array = np.array(audio_tensor)

        # Handle shape: ensure (samples,) or (samples, channels)
        if audio_array.ndim == 3:
            audio_array = audio_array[0]  # Remove batch dim
        if audio_array.ndim == 2 and audio_array.shape[0] < audio_array.shape[1]:
            audio_array = audio_array.T  # (channels, samples) -> (samples, channels)

        # Normalize
        max_val = np.abs(audio_array).max()
        if max_val > 0:
            audio_array = audio_array / max_val * 0.95

        # Write to temp file
        fmt = "wav" if output_format == "mp3" else output_format
        with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as tmp:
            sf.write(tmp.name, audio_array, sample_rate)

            if output_format == "mp3":
                return self._convert_to_mp3(tmp.name)
            return Path(tmp.name).read_bytes()
