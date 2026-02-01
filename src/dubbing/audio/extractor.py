"""
Audio extraction module - Extract audio from video files using FFmpeg
"""

import subprocess
import os
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class AudioExtractor:
    """Extract audio from video files using FFmpeg."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        codec: str = "pcm_s16le",
        output_dir: Optional[str] = None
    ):
        """
        Initialize AudioExtractor.
        
        Args:
            sample_rate: Audio sample rate (default 16000 Hz for speech processing)
            channels: Number of audio channels (1 for mono)
            codec: Audio codec to use
            output_dir: Directory for output files
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.codec = codec
        self.output_dir = Path(output_dir) if output_dir else Path("temp")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify FFmpeg is installed
        self._verify_ffmpeg()
    
    def _verify_ffmpeg(self) -> None:
        """Verify FFmpeg is installed and accessible."""
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                check=True
            )
            logger.debug(f"FFmpeg found: {result.stdout.split(chr(10))[0]}")
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(
                "FFmpeg not found. Please install it: brew install ffmpeg"
            ) from e
    
    def extract(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None
    ) -> str:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to input video file
            output_path: Path for output audio file (auto-generated if None)
            start_time: Start time in seconds (optional)
            end_time: End time in seconds (optional)
            
        Returns:
            Path to extracted audio file
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Generate output path if not provided
        if output_path is None:
            output_path = self.output_dir / f"{video_path.stem}_audio.wav"
        else:
            output_path = Path(output_path)
        
        # Build FFmpeg command
        cmd = ["ffmpeg", "-y", "-i", str(video_path)]
        
        # Add time constraints if provided
        if start_time is not None:
            cmd.extend(["-ss", str(start_time)])
        if end_time is not None:
            cmd.extend(["-to", str(end_time)])
        
        # Audio settings
        cmd.extend([
            "-vn",  # No video
            "-acodec", self.codec,
            "-ar", str(self.sample_rate),
            "-ac", str(self.channels),
            str(output_path)
        ])
        
        logger.info(f"Extracting audio from {video_path.name}...")
        logger.debug(f"Command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            logger.info(f"Audio extracted to: {output_path}")
            return str(output_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg error: {e.stderr}")
            raise RuntimeError(f"Failed to extract audio: {e.stderr}") from e
    
    def extract_segment(
        self,
        audio_path: str,
        start_time: float,
        end_time: float,
        output_path: Optional[str] = None
    ) -> str:
        """
        Extract a segment from an audio file.
        
        Args:
            audio_path: Path to input audio file
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Path for output segment
            
        Returns:
            Path to extracted segment
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_{start_time:.2f}_{end_time:.2f}.wav"
        
        cmd = [
            "ffmpeg", "-y",
            "-i", str(audio_path),
            "-ss", str(start_time),
            "-to", str(end_time),
            "-acodec", self.codec,
            "-ar", str(self.sample_rate),
            "-ac", str(self.channels),
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return str(output_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to extract segment: {e.stderr}") from e
    
    def get_duration(self, file_path: str) -> float:
        """
        Get duration of audio/video file in seconds.
        
        Args:
            file_path: Path to audio or video file
            
        Returns:
            Duration in seconds
        """
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to get duration: {e.stderr}") from e
    
    def get_metadata(self, file_path: str) -> dict:
        """
        Get metadata from audio/video file.
        
        Args:
            file_path: Path to file
            
        Returns:
            Dictionary with metadata
        """
        import json
        
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(file_path)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return json.loads(result.stdout)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to get metadata: {e.stderr}") from e
