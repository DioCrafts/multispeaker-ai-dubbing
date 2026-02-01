"""
Multispeaker AI Dubbing - Sistema de Doblaje Automático de Vídeo con IA
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from dubbing.pipeline import DubbingPipeline
from dubbing.config import Config, load_config

# Audio modules
from dubbing.audio.extractor import AudioExtractor
from dubbing.audio.processor import AudioProcessor
from dubbing.audio.merger import AudioMerger

# Core modules
from dubbing.diarization.pyannote import Diarizer
from dubbing.transcription.whisper_mlx import Transcriber
from dubbing.translation.base import Translator
from dubbing.voice.cloner import VoiceCloner
from dubbing.lipsync.wav2lip import LipSyncer

__all__ = [
    # Main
    "DubbingPipeline",
    "Config",
    "load_config",
    # Audio
    "AudioExtractor",
    "AudioProcessor", 
    "AudioMerger",
    # Core
    "Diarizer",
    "Transcriber",
    "Translator",
    "VoiceCloner",
    "LipSyncer",
]
