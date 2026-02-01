"""
Configuration management for the dubbing pipeline.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field, asdict
import yaml
import logging

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionConfig:
    """Configuration for transcription."""
    model: str = "large-v3-turbo"
    language: Optional[str] = None  # Auto-detect if None
    word_timestamps: bool = True


@dataclass
class DiarizationConfig:
    """Configuration for speaker diarization."""
    model: str = "pyannote/speaker-diarization-3.1"
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    min_segment_duration: float = 0.5
    merge_gap: float = 0.3


@dataclass
class TranslationConfig:
    """Configuration for translation."""
    provider: str = "nllb"  # nllb, deepl, openai, google
    model: str = "facebook/nllb-200-distilled-600M"
    api_key: Optional[str] = None


@dataclass
class TTSConfig:
    """Configuration for text-to-speech."""
    model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    sample_duration: float = 10.0
    adjust_speed: bool = True
    speed_tolerance: float = 0.3


@dataclass
class LipSyncConfig:
    """Configuration for lip synchronization."""
    model: str = "wav2lip_gan"  # wav2lip, wav2lip_gan
    enabled: bool = True
    quality: str = "high"  # low, medium, high


@dataclass
class PathsConfig:
    """Configuration for paths."""
    output_dir: str = "output"
    temp_dir: str = "temp"
    cache_dir: str = "cache"
    weights_dir: str = "weights"
    samples_dir: str = "samples"


@dataclass
class Config:
    """Main configuration class."""
    
    # API tokens
    hf_token: Optional[str] = None
    
    # Device settings
    device: str = "auto"  # auto, cpu, mps, cuda
    
    # Component configs
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    lipsync: LipSyncConfig = field(default_factory=LipSyncConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    
    # Processing options
    preprocess_audio: bool = True
    save_intermediate: bool = False
    
    # Logging
    log_level: str = "INFO"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    def save(self, path: str):
        """Save configuration to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
        logger.info(f"Configuration saved to: {path}")
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """Create config from dictionary."""
        # Handle nested configs
        if "transcription" in data and isinstance(data["transcription"], dict):
            data["transcription"] = TranscriptionConfig(**data["transcription"])
        if "diarization" in data and isinstance(data["diarization"], dict):
            data["diarization"] = DiarizationConfig(**data["diarization"])
        if "translation" in data and isinstance(data["translation"], dict):
            data["translation"] = TranslationConfig(**data["translation"])
        if "tts" in data and isinstance(data["tts"], dict):
            data["tts"] = TTSConfig(**data["tts"])
        if "lipsync" in data and isinstance(data["lipsync"], dict):
            data["lipsync"] = LipSyncConfig(**data["lipsync"])
        if "paths" in data and isinstance(data["paths"], dict):
            data["paths"] = PathsConfig(**data["paths"])
        
        return cls(**data)
    
    @classmethod
    def load(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)


def load_config(
    config_path: Optional[str] = None,
    env_prefix: str = "DUBBING_"
) -> Config:
    """
    Load configuration from file and environment variables.
    
    Environment variables take precedence over config file.
    
    Args:
        config_path: Path to config YAML file
        env_prefix: Prefix for environment variables
        
    Returns:
        Config object
    """
    # Start with defaults
    config = Config()
    
    # Load from file if provided
    if config_path and Path(config_path).exists():
        config = Config.load(config_path)
        logger.info(f"Loaded configuration from: {config_path}")
    
    # Override with environment variables
    if os.environ.get("HF_TOKEN"):
        config.hf_token = os.environ["HF_TOKEN"]
    
    if os.environ.get(f"{env_prefix}DEVICE"):
        config.device = os.environ[f"{env_prefix}DEVICE"]
    
    if os.environ.get("DEEPL_API_KEY"):
        config.translation.api_key = os.environ["DEEPL_API_KEY"]
    
    if os.environ.get("OPENAI_API_KEY") and config.translation.provider == "openai":
        config.translation.api_key = os.environ["OPENAI_API_KEY"]
    
    # Path overrides
    if os.environ.get(f"{env_prefix}OUTPUT_DIR"):
        config.paths.output_dir = os.environ[f"{env_prefix}OUTPUT_DIR"]
    
    if os.environ.get(f"{env_prefix}CACHE_DIR"):
        config.paths.cache_dir = os.environ[f"{env_prefix}CACHE_DIR"]
    
    if os.environ.get(f"{env_prefix}WEIGHTS_DIR"):
        config.paths.weights_dir = os.environ[f"{env_prefix}WEIGHTS_DIR"]
    
    # Log level
    if os.environ.get(f"{env_prefix}LOG_LEVEL"):
        config.log_level = os.environ[f"{env_prefix}LOG_LEVEL"]
    
    return config


def create_default_config(path: str = "config/config.yaml"):
    """Create a default configuration file."""
    config = Config()
    
    # Create directory
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    config.save(path)
    logger.info(f"Created default configuration: {path}")
    
    return config
