"""
Audio merger module - Combine and merge audio segments
"""

import subprocess
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class AudioMerger:
    """Merge and combine audio segments into timeline."""
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize AudioMerger.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir) if output_dir else Path("temp")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def merge_segments(
        self,
        segments: List[Dict[str, Any]],
        total_duration: float,
        output_path: Optional[str] = None,
        sample_rate: int = 24000
    ) -> str:
        """
        Merge audio segments into a single timeline.
        
        Args:
            segments: List of dicts with 'audio_path', 'start', 'end' keys
            total_duration: Total duration of output in seconds
            output_path: Path for output file
            sample_rate: Output sample rate
            
        Returns:
            Path to merged audio file
        """
        try:
            from pydub import AudioSegment
        except ImportError:
            raise ImportError("pydub is required. Install with: pip install pydub")
        
        if output_path is None:
            output_path = self.output_dir / "merged_audio.wav"
        
        # Create silent base track
        total_duration_ms = int(total_duration * 1000)
        final_audio = AudioSegment.silent(duration=total_duration_ms)
        
        logger.info(f"Merging {len(segments)} segments into {total_duration:.2f}s timeline")
        
        for i, segment in enumerate(segments):
            audio_path = segment.get("audio_path")
            start_time = segment.get("start", 0)
            original_duration = segment.get("end", start_time) - start_time
            
            if not audio_path or not Path(audio_path).exists():
                logger.warning(f"Segment {i} audio not found: {audio_path}")
                continue
            
            try:
                # Load segment audio
                segment_audio = AudioSegment.from_file(audio_path)
                
                # Adjust speed if needed to fit original duration
                current_duration_ms = len(segment_audio)
                target_duration_ms = int(original_duration * 1000)
                
                if abs(current_duration_ms - target_duration_ms) > 200:  # >200ms difference
                    speed_ratio = current_duration_ms / target_duration_ms
                    
                    if 0.5 <= speed_ratio <= 2.0:
                        # Time stretch using ffmpeg
                        adjusted_path = self._time_stretch(
                            audio_path,
                            speed_ratio,
                            f"temp_adjusted_{i}.wav"
                        )
                        segment_audio = AudioSegment.from_file(adjusted_path)
                        # Clean up temp file
                        try:
                            os.remove(adjusted_path)
                        except:
                            pass
                    else:
                        logger.warning(
                            f"Segment {i} speed ratio {speed_ratio:.2f} out of range, skipping adjustment"
                        )
                
                # Insert at correct position
                start_ms = int(start_time * 1000)
                final_audio = final_audio.overlay(segment_audio, position=start_ms)
                
                logger.debug(f"Merged segment {i}: {start_time:.2f}s - {segment.get('end', 0):.2f}s")
                
            except Exception as e:
                logger.error(f"Failed to merge segment {i}: {e}")
                continue
        
        # Export final audio
        final_audio = final_audio.set_frame_rate(sample_rate)
        final_audio.export(str(output_path), format="wav")
        
        logger.info(f"Merged audio saved: {output_path}")
        return str(output_path)
    
    def _time_stretch(
        self,
        audio_path: str,
        speed_ratio: float,
        output_name: str
    ) -> str:
        """
        Time stretch audio using FFmpeg.
        
        Args:
            audio_path: Input audio path
            speed_ratio: Speed multiplier
            output_name: Output filename
            
        Returns:
            Path to stretched audio
        """
        output_path = self.output_dir / output_name
        
        # Build atempo filter chain
        filters = []
        remaining = speed_ratio
        
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining:.4f}")
        
        filter_str = ",".join(filters)
        
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-af", filter_str,
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return str(output_path)
        except subprocess.CalledProcessError as e:
            logger.error(f"Time stretch failed: {e.stderr}")
            return audio_path
    
    def concatenate(
        self,
        audio_paths: List[str],
        output_path: Optional[str] = None,
        crossfade_ms: int = 0
    ) -> str:
        """
        Concatenate multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            output_path: Path for output file
            crossfade_ms: Crossfade duration between clips in milliseconds
            
        Returns:
            Path to concatenated audio
        """
        from pydub import AudioSegment
        
        if output_path is None:
            output_path = self.output_dir / "concatenated.wav"
        
        if not audio_paths:
            raise ValueError("No audio paths provided")
        
        # Load first audio
        combined = AudioSegment.from_file(audio_paths[0])
        
        # Append remaining audios
        for audio_path in audio_paths[1:]:
            if not Path(audio_path).exists():
                logger.warning(f"Audio file not found, skipping: {audio_path}")
                continue
            
            segment = AudioSegment.from_file(audio_path)
            
            if crossfade_ms > 0:
                combined = combined.append(segment, crossfade=crossfade_ms)
            else:
                combined = combined + segment
        
        combined.export(str(output_path), format="wav")
        logger.info(f"Concatenated {len(audio_paths)} files: {output_path}")
        
        return str(output_path)
    
    def mix(
        self,
        audio_paths: List[str],
        volumes: Optional[List[float]] = None,
        output_path: Optional[str] = None
    ) -> str:
        """
        Mix multiple audio tracks together.
        
        Args:
            audio_paths: List of audio file paths
            volumes: Volume levels for each track (0.0-1.0)
            output_path: Path for output file
            
        Returns:
            Path to mixed audio
        """
        from pydub import AudioSegment
        
        if output_path is None:
            output_path = self.output_dir / "mixed.wav"
        
        if volumes is None:
            volumes = [1.0] * len(audio_paths)
        
        if len(volumes) != len(audio_paths):
            raise ValueError("Number of volumes must match number of audio paths")
        
        # Load and adjust volumes
        tracks = []
        max_length = 0
        
        for audio_path, volume in zip(audio_paths, volumes):
            if not Path(audio_path).exists():
                logger.warning(f"Audio file not found, skipping: {audio_path}")
                continue
            
            track = AudioSegment.from_file(audio_path)
            
            # Adjust volume (dB)
            if volume != 1.0:
                db_change = 20 * np.log10(volume) if volume > 0 else -60
                track = track + db_change
            
            tracks.append(track)
            max_length = max(max_length, len(track))
        
        if not tracks:
            raise ValueError("No valid audio tracks to mix")
        
        # Create base and overlay all tracks
        mixed = AudioSegment.silent(duration=max_length)
        for track in tracks:
            mixed = mixed.overlay(track)
        
        mixed.export(str(output_path), format="wav")
        logger.info(f"Mixed {len(tracks)} tracks: {output_path}")
        
        return str(output_path)
    
    def replace_audio_in_video(
        self,
        video_path: str,
        audio_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Replace audio track in video file.
        
        Args:
            video_path: Path to input video
            audio_path: Path to new audio track
            output_path: Path for output video
            
        Returns:
            Path to output video
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{video_path.stem}_new_audio.mp4"
        
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            logger.info(f"Audio replaced in video: {output_path}")
            return str(output_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to replace audio: {e.stderr}") from e


# Import numpy for mix function
import numpy as np
