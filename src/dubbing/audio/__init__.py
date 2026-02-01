"""
Audio processing modules
"""

from dubbing.audio.extractor import AudioExtractor
from dubbing.audio.processor import AudioProcessor
from dubbing.audio.merger import AudioMerger
from dubbing.audio.separator import AudioSeparator, SeparationResult

__all__ = ["AudioExtractor", "AudioProcessor", "AudioMerger", "AudioSeparator", "SeparationResult"]
