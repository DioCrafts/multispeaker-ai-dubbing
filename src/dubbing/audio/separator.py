"""
Audio separation module using Demucs.
Separates vocals from background (music, applause, ambient sounds).
"""
import os
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class SeparationResult:
    """Result of audio separation."""
    vocals_path: str
    background_path: str
    success: bool
    method: str  # 'demucs' or 'fallback'


class AudioSeparator:
    """
    Separates vocals from background audio using Demucs.
    
    Demucs provides high-quality source separation, isolating:
    - Vocals (speech)
    - Background (drums, bass, other instruments, ambient sounds)
    """
    
    def __init__(self, model: str = "htdemucs", device: str = "cpu"):
        """
        Initialize separator.
        
        Args:
            model: Demucs model name ('htdemucs', 'htdemucs_ft', 'mdx_extra')
            device: Device to use ('cpu' or 'cuda')
        """
        self.model_name = model
        self.device = device
        self._model = None
    
    def _load_model(self):
        """Load Demucs model lazily."""
        if self._model is None:
            try:
                from demucs.pretrained import get_model
                logger.info(f"Loading Demucs model: {self.model_name}")
                self._model = get_model(self.model_name)
                self._model.eval()
            except ImportError:
                logger.warning("Demucs not installed")
                raise
        return self._model
    
    def separate(
        self,
        audio_path: str,
        output_dir: str,
        sample_rate: int = 22050
    ) -> SeparationResult:
        """
        Separate vocals from background.
        
        Args:
            audio_path: Path to input audio file
            output_dir: Directory for output files
            sample_rate: Output sample rate
            
        Returns:
            SeparationResult with paths to separated audio files
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        vocals_path = os.path.join(output_dir, "vocals.wav")
        background_path = os.path.join(output_dir, "background.wav")
        
        # Try Demucs first
        try:
            self._separate_with_demucs(audio_path, vocals_path, background_path, sample_rate)
            return SeparationResult(
                vocals_path=vocals_path,
                background_path=background_path,
                success=True,
                method="demucs"
            )
        except Exception as e:
            logger.warning(f"Demucs failed: {e}, using fallback")
        
        # Fallback to FFmpeg filters
        self._separate_with_ffmpeg(audio_path, vocals_path, background_path, sample_rate)
        return SeparationResult(
            vocals_path=vocals_path,
            background_path=background_path,
            success=True,
            method="fallback"
        )
    
    def _separate_with_demucs(
        self,
        audio_path: str,
        vocals_path: str,
        background_path: str,
        sample_rate: int
    ):
        """Separate using Demucs neural network."""
        import torch
        import torchaudio
        from demucs.apply import apply_model
        
        model = self._load_model()
        
        # Load audio
        wav, sr = torchaudio.load(audio_path)
        
        # Convert to stereo if mono
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        
        # Resample to 44100 (Demucs requirement)
        if sr != 44100:
            resampler = torchaudio.transforms.Resample(sr, 44100)
            wav = resampler(wav)
        
        # Add batch dimension
        wav = wav.unsqueeze(0)
        
        # Apply model
        with torch.no_grad():
            sources = apply_model(model, wav, device=self.device, progress=True)
        
        # Extract sources: [batch, sources, channels, samples]
        # htdemucs: 0=drums, 1=bass, 2=other, 3=vocals
        vocals = sources[0, 3]  # [2, samples]
        background = sources[0, 0] + sources[0, 1] + sources[0, 2]
        
        # Save at 44100
        torchaudio.save(vocals_path + ".temp.wav", vocals, 44100)
        torchaudio.save(background_path + ".temp.wav", background, 44100)
        
        # Convert to target sample rate
        for src, dst in [(vocals_path + ".temp.wav", vocals_path),
                         (background_path + ".temp.wav", background_path)]:
            subprocess.run([
                'ffmpeg', '-y', '-i', src,
                '-ar', str(sample_rate), '-ac', '1',
                dst
            ], capture_output=True, check=True)
            os.remove(src)
        
        logger.info("Demucs separation completed")
    
    def _separate_with_ffmpeg(
        self,
        audio_path: str,
        vocals_path: str,
        background_path: str,
        sample_rate: int
    ):
        """Fallback separation using FFmpeg filters (less accurate)."""
        logger.warning("Using FFmpeg fallback - quality will be reduced")
        
        # Extract vocal frequencies (200Hz - 4000Hz)
        subprocess.run([
            'ffmpeg', '-y', '-i', audio_path,
            '-af', 'highpass=f=200,lowpass=f=4000',
            '-ar', str(sample_rate), '-ac', '1',
            vocals_path
        ], capture_output=True)
        
        # Background: everything else (approximation)
        subprocess.run([
            'ffmpeg', '-y', '-i', audio_path,
            '-af', 'lowpass=f=200,highpass=f=4000,volume=0.5',
            '-ar', str(sample_rate), '-ac', '1',
            background_path
        ], capture_output=True)
