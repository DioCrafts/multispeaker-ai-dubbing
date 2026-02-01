"""
Transcription module using MLX Whisper (optimized for Apple Silicon)
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class Word:
    """Represents a transcribed word with timing."""
    word: str
    start: float
    end: float
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "word": self.word,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence
        }


@dataclass
class TranscriptSegment:
    """Represents a transcript segment (sentence/phrase)."""
    text: str
    start: float
    end: float
    words: List[Word] = field(default_factory=list)
    speaker: Optional[str] = None
    language: Optional[str] = None
    
    @property
    def duration(self) -> float:
        return self.end - self.start
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "language": self.language,
            "words": [w.to_dict() for w in self.words]
        }


@dataclass
class TranscriptionResult:
    """Result from transcription."""
    text: str
    segments: List[TranscriptSegment]
    language: str
    audio_path: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "audio_path": self.audio_path,
            "segments": [s.to_dict() for s in self.segments]
        }
    
    def get_text_for_speaker(self, speaker: str) -> str:
        """Get concatenated text for a specific speaker."""
        return " ".join(
            s.text for s in self.segments 
            if s.speaker == speaker
        )


class Transcriber:
    """Speech-to-text transcription using MLX Whisper (Apple Silicon optimized)."""
    
    # Available models (MLX versions)
    MODELS = {
        "tiny": "mlx-community/whisper-tiny",
        "base": "mlx-community/whisper-base",
        "small": "mlx-community/whisper-small",
        "medium": "mlx-community/whisper-medium",
        "large": "mlx-community/whisper-large-v3",
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    }
    
    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        language: Optional[str] = None,
        device: str = "auto"
    ):
        """
        Initialize Transcriber.
        
        Args:
            model_name: Whisper model to use (tiny, base, small, medium, large, large-v3-turbo)
            language: Language code or None for auto-detection
            device: Device to use (auto, cpu, mps)
        """
        self.model_name = self.MODELS.get(model_name, model_name)
        self.language = language
        self.device = device
        self._mlx_available = None
    
    def _check_mlx_available(self) -> bool:
        """Check if MLX is available."""
        if self._mlx_available is not None:
            return self._mlx_available
        
        try:
            import mlx_whisper
            self._mlx_available = True
            logger.info("MLX Whisper available - using Apple Silicon acceleration")
        except ImportError:
            self._mlx_available = False
            logger.warning("MLX Whisper not available, falling back to standard Whisper")
        
        return self._mlx_available
    
    def process(
        self,
        audio_path: str,
        word_timestamps: bool = True
    ) -> TranscriptionResult:
        """
        Transcribe audio file.
        
        Args:
            audio_path: Path to audio file
            word_timestamps: Whether to include word-level timestamps
            
        Returns:
            TranscriptionResult with transcription and segments
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"📝 Transcribing: {audio_path.name}")
        
        if self._check_mlx_available():
            return self._transcribe_mlx(str(audio_path), word_timestamps)
        else:
            return self._transcribe_standard(str(audio_path), word_timestamps)
    
    def _transcribe_mlx(
        self,
        audio_path: str,
        word_timestamps: bool
    ) -> TranscriptionResult:
        """Transcribe using MLX Whisper (Apple Silicon optimized)."""
        import mlx_whisper
        
        kwargs = {
            "path_or_hf_repo": self.model_name,
            "word_timestamps": word_timestamps,
        }
        
        if self.language:
            kwargs["language"] = self.language
        
        result = mlx_whisper.transcribe(audio_path, **kwargs)
        
        return self._parse_result(result, audio_path)
    
    def _transcribe_standard(
        self,
        audio_path: str,
        word_timestamps: bool
    ) -> TranscriptionResult:
        """Transcribe using standard Whisper (fallback)."""
        try:
            import whisper
        except ImportError:
            raise ImportError(
                "Neither mlx-whisper nor whisper is installed. "
                "Install with: pip install mlx-whisper (recommended for Mac) or pip install openai-whisper"
            )
        
        # Map MLX model names to standard Whisper
        model_map = {
            "mlx-community/whisper-tiny": "tiny",
            "mlx-community/whisper-base": "base",
            "mlx-community/whisper-small": "small",
            "mlx-community/whisper-medium": "medium",
            "mlx-community/whisper-large-v3": "large-v3",
            "mlx-community/whisper-large-v3-turbo": "large-v3",
        }
        
        model_name = model_map.get(self.model_name, "large-v3")
        
        logger.info(f"Loading standard Whisper model: {model_name}")
        model = whisper.load_model(model_name)
        
        kwargs = {"word_timestamps": word_timestamps}
        if self.language:
            kwargs["language"] = self.language
        
        result = model.transcribe(audio_path, **kwargs)
        
        return self._parse_result(result, audio_path)
    
    def _parse_result(
        self,
        result: Dict[str, Any],
        audio_path: str
    ) -> TranscriptionResult:
        """Parse Whisper result into our data structures."""
        segments = []
        
        for seg in result.get("segments", []):
            words = []
            
            for word_data in seg.get("words", []):
                word = Word(
                    word=word_data.get("word", "").strip(),
                    start=word_data.get("start", 0),
                    end=word_data.get("end", 0),
                    confidence=word_data.get("probability", 1.0)
                )
                words.append(word)
            
            segment = TranscriptSegment(
                text=seg.get("text", "").strip(),
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                words=words,
                language=result.get("language")
            )
            segments.append(segment)
        
        return TranscriptionResult(
            text=result.get("text", "").strip(),
            segments=segments,
            language=result.get("language", "unknown"),
            audio_path=audio_path
        )
    
    def align_with_speakers(
        self,
        transcription: TranscriptionResult,
        diarization_result: "DiarizationResult"
    ) -> TranscriptionResult:
        """
        Align transcription segments with speaker diarization.
        
        Args:
            transcription: Transcription result
            diarization_result: Diarization result with speaker segments
            
        Returns:
            Updated TranscriptionResult with speaker labels
        """
        from dubbing.diarization.pyannote import DiarizationResult
        
        logger.info("Aligning transcription with speakers...")
        
        for segment in transcription.segments:
            # Find overlapping speaker segment
            best_speaker = None
            best_overlap = 0
            
            for spk_seg in diarization_result.segments:
                # Calculate overlap
                overlap_start = max(segment.start, spk_seg.start)
                overlap_end = min(segment.end, spk_seg.end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = spk_seg.speaker
            
            segment.speaker = best_speaker
        
        logger.info("✅ Transcription aligned with speakers")
        return transcription
    
    def split_by_speakers(
        self,
        transcription: TranscriptionResult
    ) -> Dict[str, List[TranscriptSegment]]:
        """
        Split transcription by speakers.
        
        Args:
            transcription: Transcription with speaker labels
            
        Returns:
            Dictionary mapping speaker ID to their segments
        """
        speaker_segments = {}
        
        for segment in transcription.segments:
            speaker = segment.speaker or "UNKNOWN"
            if speaker not in speaker_segments:
                speaker_segments[speaker] = []
            speaker_segments[speaker].append(segment)
        
        return speaker_segments
