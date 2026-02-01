"""
Transcription modules
"""

from dubbing.transcription.whisper_mlx import (
    Transcriber,
    TranscriptionResult,
    TranscriptSegment,
    Word
)

__all__ = ["Transcriber", "TranscriptionResult", "TranscriptSegment", "Word"]
