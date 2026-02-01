"""
Audio processing module - Audio preprocessing and enhancement
"""

import subprocess
import os
from pathlib import Path
from typing import Optional, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)


class AudioProcessor:
    """Audio preprocessing and enhancement utilities."""
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize AudioProcessor.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir) if output_dir else Path("temp")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def normalize(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        target_level: float = -3.0
    ) -> str:
        """
        Normalize audio volume.
        
        Args:
            audio_path: Path to input audio
            output_path: Path for output (auto-generated if None)
            target_level: Target peak level in dB
            
        Returns:
            Path to normalized audio
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_normalized.wav"
        
        # Two-pass normalization for best results
        # First pass: measure levels
        cmd_measure = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-"
        ]
        
        try:
            result = subprocess.run(
                cmd_measure,
                capture_output=True,
                text=True
            )
            
            # Simple normalization
            cmd = [
                "ffmpeg", "-y", "-i", str(audio_path),
                "-af", f"loudnorm=I=-16:TP={target_level}:LRA=11",
                str(output_path)
            ]
            
            subprocess.run(cmd, capture_output=True, check=True)
            logger.info(f"Audio normalized: {output_path}")
            return str(output_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Normalization failed: {e.stderr}")
            raise RuntimeError(f"Failed to normalize audio: {e.stderr}") from e
    
    def reduce_noise(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        noise_reduction_amount: float = 0.21
    ) -> str:
        """
        Reduce background noise using noisereduce library.
        
        Args:
            audio_path: Path to input audio
            output_path: Path for output
            noise_reduction_amount: Amount of noise reduction (0-1)
            
        Returns:
            Path to denoised audio
        """
        try:
            import noisereduce as nr
            from pydub import AudioSegment
        except ImportError:
            logger.warning("noisereduce not installed. Skipping noise reduction.")
            return audio_path
        
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_denoised.wav"
        
        # Load audio
        audio = AudioSegment.from_file(str(audio_path))
        samples = np.array(audio.get_array_of_samples()).astype(np.float32)
        
        # Normalize to [-1, 1]
        samples = samples / np.max(np.abs(samples))
        
        # Apply noise reduction
        reduced = nr.reduce_noise(
            y=samples,
            sr=audio.frame_rate,
            prop_decrease=noise_reduction_amount
        )
        
        # Convert back
        reduced = (reduced * 32767).astype(np.int16)
        
        # Save
        denoised_audio = AudioSegment(
            reduced.tobytes(),
            frame_rate=audio.frame_rate,
            sample_width=2,
            channels=audio.channels
        )
        denoised_audio.export(str(output_path), format="wav")
        
        logger.info(f"Noise reduced: {output_path}")
        return str(output_path)
    
    def apply_eq(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        bass_boost: float = 0,
        treble_boost: float = 0
    ) -> str:
        """
        Apply EQ to audio.
        
        Args:
            audio_path: Path to input audio
            output_path: Path for output
            bass_boost: Bass boost in dB
            treble_boost: Treble boost in dB
            
        Returns:
            Path to processed audio
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_eq.wav"
        
        filters = []
        if bass_boost != 0:
            filters.append(f"bass=g={bass_boost}")
        if treble_boost != 0:
            filters.append(f"treble=g={treble_boost}")
        
        if not filters:
            # No EQ applied, just copy
            import shutil
            shutil.copy(audio_path, output_path)
            return str(output_path)
        
        filter_chain = ",".join(filters)
        
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-af", filter_chain,
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return str(output_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to apply EQ: {e.stderr}") from e
    
    def apply_compression(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        threshold: float = -20,
        ratio: float = 4,
        attack: float = 5,
        release: float = 50
    ) -> str:
        """
        Apply dynamic range compression.
        
        Args:
            audio_path: Path to input audio
            output_path: Path for output
            threshold: Threshold in dB
            ratio: Compression ratio
            attack: Attack time in ms
            release: Release time in ms
            
        Returns:
            Path to compressed audio
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_compressed.wav"
        
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-af", f"acompressor=threshold={threshold}dB:ratio={ratio}:attack={attack}:release={release}",
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return str(output_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to apply compression: {e.stderr}") from e
    
    def change_speed(
        self,
        audio_path: str,
        speed_ratio: float,
        output_path: Optional[str] = None,
        preserve_pitch: bool = True
    ) -> str:
        """
        Change audio playback speed.
        
        Args:
            audio_path: Path to input audio
            speed_ratio: Speed multiplier (1.0 = original, 1.5 = 50% faster)
            output_path: Path for output
            preserve_pitch: Whether to preserve pitch when changing speed
            
        Returns:
            Path to speed-adjusted audio
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_speed{speed_ratio:.2f}.wav"
        
        if preserve_pitch:
            # Use rubberband for high-quality pitch-preserving time stretch
            filter_str = f"atempo={speed_ratio}"
            
            # atempo only accepts values between 0.5 and 2.0
            # Chain multiple filters for larger changes
            if speed_ratio < 0.5 or speed_ratio > 2.0:
                filters = []
                remaining = speed_ratio
                while remaining > 2.0:
                    filters.append("atempo=2.0")
                    remaining /= 2.0
                while remaining < 0.5:
                    filters.append("atempo=0.5")
                    remaining /= 0.5
                filters.append(f"atempo={remaining}")
                filter_str = ",".join(filters)
        else:
            # Simple speed change (changes pitch)
            filter_str = f"asetrate=44100*{speed_ratio},aresample=44100"
        
        cmd = [
            "ffmpeg", "-y", "-i", str(audio_path),
            "-af", filter_str,
            str(output_path)
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            return str(output_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to change speed: {e.stderr}") from e
    
    def preprocess_for_tts(
        self,
        audio_path: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Apply full preprocessing pipeline for TTS voice cloning.
        
        Args:
            audio_path: Path to input audio
            output_path: Path for output
            
        Returns:
            Path to preprocessed audio
        """
        audio_path = Path(audio_path)
        
        if output_path is None:
            output_path = self.output_dir / f"{audio_path.stem}_preprocessed.wav"
        
        # Pipeline: normalize -> denoise -> slight compression
        temp1 = self.normalize(str(audio_path))
        temp2 = self.reduce_noise(temp1)
        final = self.apply_compression(temp2, str(output_path), threshold=-25, ratio=2)
        
        # Clean up temp files
        for temp in [temp1, temp2]:
            if Path(temp).exists() and temp != str(output_path):
                try:
                    os.remove(temp)
                except:
                    pass
        
        return final
