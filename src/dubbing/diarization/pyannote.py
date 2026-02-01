"""
Speaker Diarization module using PyAnnote.audio
Detects and separates different speakers in audio.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    """Represents a speaker segment with timing information."""
    speaker: str
    start: float
    end: float
    duration: float = field(init=False)
    
    def __post_init__(self):
        self.duration = self.end - self.start
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker": self.speaker,
            "start": self.start,
            "end": self.end,
            "duration": self.duration
        }


@dataclass
class DiarizationResult:
    """Result from speaker diarization."""
    segments: List[SpeakerSegment]
    speakers: List[str]
    audio_path: str
    total_duration: float
    
    @property
    def num_speakers(self) -> int:
        return len(self.speakers)
    
    def get_speaker_segments(self, speaker: str) -> List[SpeakerSegment]:
        """Get all segments for a specific speaker."""
        return [s for s in self.segments if s.speaker == speaker]
    
    def get_speaker_duration(self, speaker: str) -> float:
        """Get total speaking time for a speaker."""
        return sum(s.duration for s in self.get_speaker_segments(speaker))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "audio_path": self.audio_path,
            "total_duration": self.total_duration,
            "num_speakers": self.num_speakers,
            "speakers": self.speakers,
            "segments": [s.to_dict() for s in self.segments]
        }


class Diarizer:
    """Speaker diarization using PyAnnote.audio."""
    
    def __init__(
        self,
        hf_token: Optional[str] = None,
        model_name: str = "pyannote/speaker-diarization-3.1",
        device: str = "cpu",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        output_dir: Optional[str] = None
    ):
        """
        Initialize Diarizer.
        
        Args:
            hf_token: HuggingFace token for PyAnnote models
            model_name: PyAnnote model to use
            device: Device to run on (cpu, mps, cuda)
            min_speakers: Minimum number of speakers (optional)
            max_speakers: Maximum number of speakers (optional)
            output_dir: Directory for output files
        """
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.model_name = model_name
        self.device = device
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.output_dir = Path(output_dir) if output_dir else Path("samples")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._pipeline = None
    
    def _load_pipeline(self):
        """Lazy load the PyAnnote pipeline."""
        if self._pipeline is not None:
            return
        
        try:
            from pyannote.audio import Pipeline
            import torch
        except ImportError:
            raise ImportError(
                "pyannote.audio is required for diarization. "
                "Install with: pip install pyannote.audio"
            )
        
        if not self.hf_token:
            raise ValueError(
                "HuggingFace token is required for PyAnnote models. "
                "Get one at: https://huggingface.co/settings/tokens\n"
                "Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1"
            )
        
        logger.info(f"Loading diarization model: {self.model_name}")
        
        self._pipeline = Pipeline.from_pretrained(
            self.model_name,
            use_auth_token=self.hf_token
        )
        
        # Move to device if supported
        # Note: PyAnnote MPS support is limited, CPU is recommended for Apple Silicon
        if self.device == "cuda":
            import torch
            if torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))
        
        logger.info("Diarization model loaded")
    
    def process(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None
    ) -> DiarizationResult:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Exact number of speakers (optional)
            
        Returns:
            DiarizationResult with speaker segments
        """
        self._load_pipeline()
        
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"🎙️ Diarizing audio: {audio_path.name}")
        
        # Prepare kwargs
        kwargs = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        elif self.min_speakers is not None or self.max_speakers is not None:
            if self.min_speakers is not None:
                kwargs["min_speakers"] = self.min_speakers
            if self.max_speakers is not None:
                kwargs["max_speakers"] = self.max_speakers
        
        # Run diarization
        diarization = self._pipeline(str(audio_path), **kwargs)
        
        # Extract segments
        segments = []
        speakers_set = set()
        
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segment = SpeakerSegment(
                speaker=speaker,
                start=turn.start,
                end=turn.end
            )
            segments.append(segment)
            speakers_set.add(speaker)
        
        speakers = sorted(list(speakers_set))
        
        # Get total duration
        from dubbing.audio.extractor import AudioExtractor
        extractor = AudioExtractor()
        total_duration = extractor.get_duration(str(audio_path))
        
        result = DiarizationResult(
            segments=segments,
            speakers=speakers,
            audio_path=str(audio_path),
            total_duration=total_duration
        )
        
        logger.info(f"✅ Detected {result.num_speakers} speakers with {len(segments)} segments")
        
        return result
    
    def extract_speaker_samples(
        self,
        audio_path: str,
        diarization_result: DiarizationResult,
        sample_duration: float = 10.0,
        min_sample_duration: float = 3.0
    ) -> Dict[str, str]:
        """
        Extract audio samples for each speaker for voice cloning.
        
        Args:
            audio_path: Path to source audio
            diarization_result: Diarization result with speaker segments
            sample_duration: Target sample duration in seconds
            min_sample_duration: Minimum acceptable sample duration
            
        Returns:
            Dictionary mapping speaker ID to sample audio path
        """
        from pydub import AudioSegment
        
        audio_path = Path(audio_path)
        audio = AudioSegment.from_file(str(audio_path))
        
        speaker_samples = {}
        
        for speaker in diarization_result.speakers:
            # Get segments for this speaker
            speaker_segments = diarization_result.get_speaker_segments(speaker)
            
            if not speaker_segments:
                logger.warning(f"No segments found for speaker: {speaker}")
                continue
            
            # Find best segment (longest, up to sample_duration)
            best_segment = None
            best_duration = 0
            
            for seg in speaker_segments:
                if seg.duration > best_duration and seg.duration >= min_sample_duration:
                    best_segment = seg
                    best_duration = min(seg.duration, sample_duration)
            
            if best_segment is None:
                # Fall back to concatenating segments
                logger.warning(f"No single segment long enough for {speaker}, concatenating")
                combined_duration = 0
                combined_segments = []
                
                for seg in sorted(speaker_segments, key=lambda x: -x.duration):
                    combined_segments.append(seg)
                    combined_duration += seg.duration
                    if combined_duration >= sample_duration:
                        break
                
                if combined_duration < min_sample_duration:
                    logger.warning(f"Not enough audio for speaker {speaker}")
                    continue
                
                # Extract and concatenate
                combined_audio = AudioSegment.empty()
                for seg in combined_segments:
                    start_ms = int(seg.start * 1000)
                    end_ms = int(seg.end * 1000)
                    combined_audio += audio[start_ms:end_ms]
                
                sample_path = self.output_dir / f"{speaker}_sample.wav"
                combined_audio.export(str(sample_path), format="wav")
                speaker_samples[speaker] = str(sample_path)
            else:
                # Extract single segment
                start_ms = int(best_segment.start * 1000)
                end_ms = int(min(best_segment.end, best_segment.start + sample_duration) * 1000)
                
                sample_audio = audio[start_ms:end_ms]
                sample_path = self.output_dir / f"{speaker}_sample.wav"
                sample_audio.export(str(sample_path), format="wav")
                
                speaker_samples[speaker] = str(sample_path)
                logger.debug(f"Extracted {(end_ms-start_ms)/1000:.2f}s sample for {speaker}")
        
        logger.info(f"Extracted samples for {len(speaker_samples)} speakers")
        return speaker_samples
    
    def merge_short_segments(
        self,
        diarization_result: DiarizationResult,
        min_duration: float = 0.5,
        max_gap: float = 0.3
    ) -> DiarizationResult:
        """
        Merge short segments from the same speaker.
        
        Args:
            diarization_result: Original diarization result
            min_duration: Minimum segment duration
            max_gap: Maximum gap between segments to merge
            
        Returns:
            New DiarizationResult with merged segments
        """
        if not diarization_result.segments:
            return diarization_result
        
        merged = []
        current = None
        
        for segment in sorted(diarization_result.segments, key=lambda x: x.start):
            if current is None:
                current = SpeakerSegment(
                    speaker=segment.speaker,
                    start=segment.start,
                    end=segment.end
                )
            elif (segment.speaker == current.speaker and 
                  segment.start - current.end <= max_gap):
                # Extend current segment
                current = SpeakerSegment(
                    speaker=current.speaker,
                    start=current.start,
                    end=segment.end
                )
            else:
                # Save current and start new
                if current.duration >= min_duration:
                    merged.append(current)
                current = SpeakerSegment(
                    speaker=segment.speaker,
                    start=segment.start,
                    end=segment.end
                )
        
        # Don't forget last segment
        if current is not None and current.duration >= min_duration:
            merged.append(current)
        
        return DiarizationResult(
            segments=merged,
            speakers=diarization_result.speakers,
            audio_path=diarization_result.audio_path,
            total_duration=diarization_result.total_duration
        )
