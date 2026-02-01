"""
Voice Cloning module using Coqui TTS (XTTS-v2)
Clone voices and synthesize speech with the cloned voice.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class SynthesizedSegment:
    """Represents a synthesized audio segment."""
    text: str
    audio_path: str
    speaker: str
    start: float
    end: float
    original_duration: float
    synthesized_duration: float
    language: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "audio_path": self.audio_path,
            "speaker": self.speaker,
            "start": self.start,
            "end": self.end,
            "original_duration": self.original_duration,
            "synthesized_duration": self.synthesized_duration,
            "language": self.language
        }


@dataclass
class VoiceCloningResult:
    """Result from voice cloning and synthesis."""
    segments: List[SynthesizedSegment]
    speaker_samples: Dict[str, str]
    language: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "speaker_samples": self.speaker_samples,
            "segments": [s.to_dict() for s in self.segments]
        }


class VoiceCloner:
    """Voice cloning and TTS using Coqui XTTS-v2."""
    
    # Supported languages for XTTS-v2
    SUPPORTED_LANGUAGES = [
        "en", "es", "fr", "de", "it", "pt", "pl", "tr",
        "ru", "nl", "cs", "ar", "zh", "ja", "hu", "ko", "hi"
    ]
    
    def __init__(
        self,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        device: str = "auto",
        output_dir: Optional[str] = None
    ):
        """
        Initialize VoiceCloner.
        
        Args:
            model_name: TTS model to use
            device: Device to run on (auto, cpu, mps, cuda)
            output_dir: Directory for output audio files
        """
        self.model_name = model_name
        self.device = device
        self.output_dir = Path(output_dir) if output_dir else Path("temp/tts")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._tts = None
    
    def _load_model(self):
        """Lazy load the TTS model."""
        if self._tts is not None:
            return
        
        try:
            from TTS.api import TTS
        except ImportError:
            raise ImportError(
                "Coqui TTS is required for voice cloning. "
                "Install with: pip install TTS"
            )
        
        logger.info(f"Loading TTS model: {self.model_name}")
        
        # Determine GPU usage
        gpu = False
        if self.device == "auto":
            try:
                import torch
                gpu = torch.cuda.is_available()
                # Note: MPS (Apple Silicon) support is limited for TTS
            except ImportError:
                pass
        elif self.device == "cuda":
            gpu = True
        
        self._tts = TTS(self.model_name, gpu=gpu)
        logger.info(f"TTS model loaded (GPU: {gpu})")
    
    def is_language_supported(self, language: str) -> bool:
        """Check if language is supported for TTS."""
        return language.lower() in self.SUPPORTED_LANGUAGES
    
    def synthesize(
        self,
        translation_result: "TranslationResult",
        speaker_samples: Dict[str, str],
        language: Optional[str] = None
    ) -> VoiceCloningResult:
        """
        Synthesize audio from translated text with cloned voices.
        
        Args:
            translation_result: TranslationResult with translated segments
            speaker_samples: Dict mapping speaker ID to sample audio path
            language: Target language (uses translation target if None)
            
        Returns:
            VoiceCloningResult with synthesized segments
        """
        from dubbing.translation.base import TranslationResult
        
        self._load_model()
        
        language = language or translation_result.target_language
        
        if not self.is_language_supported(language):
            logger.warning(
                f"Language '{language}' may not be fully supported. "
                f"Supported: {self.SUPPORTED_LANGUAGES}"
            )
        
        logger.info(f"🗣️ Synthesizing {len(translation_result.segments)} segments in {language}")
        
        synthesized_segments = []
        
        for i, segment in enumerate(translation_result.segments):
            if not segment.translated_text.strip():
                continue
            
            speaker = segment.speaker or "UNKNOWN"
            
            # Get speaker sample
            sample_path = speaker_samples.get(speaker)
            if not sample_path or not Path(sample_path).exists():
                logger.warning(f"No sample for speaker {speaker}, using first available")
                sample_path = next(iter(speaker_samples.values()), None)
                if not sample_path:
                    raise ValueError("No speaker samples available")
            
            # Generate output path
            output_path = self.output_dir / f"synth_{i:04d}_{speaker}.wav"
            
            try:
                # Synthesize with voice cloning
                self._tts.tts_to_file(
                    text=segment.translated_text,
                    speaker_wav=sample_path,
                    language=language,
                    file_path=str(output_path),
                    split_sentences=True
                )
                
                # Get duration of synthesized audio
                from pydub import AudioSegment
                synth_audio = AudioSegment.from_file(str(output_path))
                synth_duration = len(synth_audio) / 1000.0
                
                synthesized = SynthesizedSegment(
                    text=segment.translated_text,
                    audio_path=str(output_path),
                    speaker=speaker,
                    start=segment.start,
                    end=segment.end,
                    original_duration=segment.end - segment.start,
                    synthesized_duration=synth_duration,
                    language=language
                )
                synthesized_segments.append(synthesized)
                
                logger.debug(
                    f"Synthesized segment {i}: {synth_duration:.2f}s "
                    f"(original: {synthesized.original_duration:.2f}s)"
                )
                
            except Exception as e:
                logger.error(f"Failed to synthesize segment {i}: {e}")
                continue
        
        logger.info(f"✅ Synthesized {len(synthesized_segments)} segments")
        
        return VoiceCloningResult(
            segments=synthesized_segments,
            speaker_samples=speaker_samples,
            language=language
        )
    
    def synthesize_text(
        self,
        text: str,
        speaker_wav: str,
        language: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Synthesize single text with cloned voice.
        
        Args:
            text: Text to synthesize
            speaker_wav: Path to speaker sample audio
            language: Target language
            output_path: Output file path
            
        Returns:
            Path to synthesized audio
        """
        self._load_model()
        
        if output_path is None:
            output_path = self.output_dir / "synthesized.wav"
        
        self._tts.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language=language,
            file_path=str(output_path),
            split_sentences=True
        )
        
        return str(output_path)
    
    def adjust_duration(
        self,
        synthesized_result: VoiceCloningResult,
        tolerance: float = 0.3
    ) -> VoiceCloningResult:
        """
        Adjust synthesized audio duration to match original timing.
        
        Args:
            synthesized_result: VoiceCloningResult to adjust
            tolerance: Maximum duration difference ratio to adjust
            
        Returns:
            Updated VoiceCloningResult with adjusted segments
        """
        from dubbing.audio.processor import AudioProcessor
        
        processor = AudioProcessor(output_dir=str(self.output_dir))
        adjusted_segments = []
        
        for segment in synthesized_result.segments:
            duration_ratio = segment.synthesized_duration / segment.original_duration
            
            if abs(duration_ratio - 1.0) > tolerance:
                # Need to adjust speed
                speed_factor = duration_ratio  # Speed up if synth is longer
                
                if 0.5 <= speed_factor <= 2.0:
                    adjusted_path = processor.change_speed(
                        segment.audio_path,
                        speed_factor,
                        preserve_pitch=True
                    )
                    
                    # Get new duration
                    from pydub import AudioSegment
                    adjusted_audio = AudioSegment.from_file(adjusted_path)
                    new_duration = len(adjusted_audio) / 1000.0
                    
                    # Update segment
                    segment.audio_path = adjusted_path
                    segment.synthesized_duration = new_duration
                    
                    logger.debug(
                        f"Adjusted segment duration: {duration_ratio:.2f}x -> "
                        f"{new_duration/segment.original_duration:.2f}x"
                    )
            
            adjusted_segments.append(segment)
        
        return VoiceCloningResult(
            segments=adjusted_segments,
            speaker_samples=synthesized_result.speaker_samples,
            language=synthesized_result.language
        )
    
    def get_available_models(self) -> List[str]:
        """Get list of available TTS models."""
        try:
            from TTS.api import TTS
            return TTS().list_models()
        except ImportError:
            return [self.model_name]
