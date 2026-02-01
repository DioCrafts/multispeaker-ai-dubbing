"""
Lip Sync module using Wav2Lip
Synchronize lip movements with dubbed audio.
"""

import os
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class LipSyncResult:
    """Result from lip sync processing."""
    output_path: str
    video_path: str
    audio_path: str
    duration: float
    success: bool
    message: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "video_path": self.video_path,
            "audio_path": self.audio_path,
            "duration": self.duration,
            "success": self.success,
            "message": self.message
        }


class LipSyncer:
    """
    Lip synchronization using Wav2Lip.
    
    Wav2Lip is the state-of-the-art for lip sync generation.
    It modifies the lip movements in the video to match the dubbed audio.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        quality: str = "high",
        weights_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize LipSyncer.
        
        Args:
            model_path: Path to Wav2Lip model weights
            device: Device to run on (cpu, mps, cuda)
            quality: Quality preset (low, medium, high)
            weights_dir: Directory containing model weights
            output_dir: Directory for output files
            cache_dir: Directory for caching intermediate files
        """
        self.device = device
        self.quality = quality
        self.weights_dir = Path(weights_dir) if weights_dir else Path("weights")
        self.output_dir = Path(output_dir) if output_dir else Path("output")
        self.cache_dir = Path(cache_dir) if cache_dir else Path("cache")
        
        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Model paths
        if model_path:
            self.model_path = Path(model_path)
        else:
            # Default to wav2lip_gan for best quality
            model_name = "wav2lip_gan.pth" if quality == "high" else "wav2lip.pth"
            self.model_path = self.weights_dir / model_name
        
        self._lip_sync_available = None
    
    def _check_lipsync_available(self) -> bool:
        """Check if lip sync library is available."""
        if self._lip_sync_available is not None:
            return self._lip_sync_available
        
        try:
            from lipsync import LipSync
            self._lip_sync_available = True
            logger.info("LipSync library available")
        except ImportError:
            self._lip_sync_available = False
            logger.warning(
                "lipsync library not available. Install with:\n"
                "git clone https://github.com/mowshon/lipsync\n"
                "cd lipsync && pip install -e ."
            )
        
        return self._lip_sync_available
    
    def _check_model_weights(self) -> bool:
        """Check if model weights are available."""
        if self.model_path.exists():
            return True
        
        logger.warning(
            f"Wav2Lip model weights not found at: {self.model_path}\n"
            f"Download from: https://github.com/Rudrabha/Wav2Lip\n"
            f"Place wav2lip_gan.pth in: {self.weights_dir}"
        )
        return False
    
    def sync(
        self,
        video_path: str,
        audio_path: str,
        output_path: Optional[str] = None,
        face_detection_batch: int = 16,
        resize_factor: int = 1
    ) -> LipSyncResult:
        """
        Apply lip sync to video with new audio.
        
        Args:
            video_path: Path to input video
            audio_path: Path to dubbed audio
            output_path: Path for output video
            face_detection_batch: Batch size for face detection
            resize_factor: Resize factor for processing (higher = faster but lower quality)
            
        Returns:
            LipSyncResult with output path and status
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if output_path is None:
            output_path = self.output_dir / f"{video_path.stem}_lipsynced.mp4"
        else:
            output_path = Path(output_path)
        
        logger.info(f"👄 Applying lip sync to: {video_path.name}")
        
        # Get video duration
        duration = self._get_duration(str(video_path))
        
        # Try lipsync library first
        if self._check_lipsync_available() and self._check_model_weights():
            try:
                result = self._sync_with_lipsync(
                    str(video_path),
                    str(audio_path),
                    str(output_path),
                    face_detection_batch,
                    resize_factor
                )
                return result
            except Exception as e:
                logger.warning(f"LipSync library failed: {e}. Trying fallback...")
        
        # Fallback: Just replace audio without lip sync
        logger.warning("Lip sync not available. Replacing audio only.")
        result = self._fallback_audio_replace(
            str(video_path),
            str(audio_path),
            str(output_path),
            duration
        )
        
        return result
    
    def _sync_with_lipsync(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        face_detection_batch: int,
        resize_factor: int
    ) -> LipSyncResult:
        """Sync using lipsync library."""
        from lipsync import LipSync
        
        # Determine model type
        model_type = "wav2lip_gan" if "gan" in str(self.model_path).lower() else "wav2lip"
        
        lip = LipSync(
            model=model_type,
            checkpoint_path=str(self.model_path),
            device=self.device,
            cache_dir=str(self.cache_dir),
            save_cache=True
        )
        
        lip.sync(
            video_path=video_path,
            audio_path=audio_path,
            output_path=output_path
        )
        
        duration = self._get_duration(output_path)
        
        logger.info(f"✅ Lip sync complete: {output_path}")
        
        return LipSyncResult(
            output_path=output_path,
            video_path=video_path,
            audio_path=audio_path,
            duration=duration,
            success=True,
            message="Lip sync applied successfully"
        )
    
    def _fallback_audio_replace(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
        duration: float
    ) -> LipSyncResult:
        """Fallback: Replace audio without lip sync."""
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            output_path
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            
            return LipSyncResult(
                output_path=output_path,
                video_path=video_path,
                audio_path=audio_path,
                duration=duration,
                success=True,
                message="Audio replaced (lip sync not available)"
            )
        except subprocess.CalledProcessError as e:
            return LipSyncResult(
                output_path="",
                video_path=video_path,
                audio_path=audio_path,
                duration=duration,
                success=False,
                message=f"Failed to replace audio: {e.stderr}"
            )
    
    def _get_duration(self, file_path: str) -> float:
        """Get duration of video/audio file."""
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
        except:
            return 0.0
    
    def download_models(self) -> bool:
        """
        Download Wav2Lip model weights.
        
        Returns:
            True if download successful
        """
        logger.info("Downloading Wav2Lip models...")
        
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        
        # Model URLs (these are example URLs - actual download may require manual steps)
        models = {
            "wav2lip.pth": "https://github.com/Rudrabha/Wav2Lip/releases/download/v1.0/wav2lip.pth",
            "wav2lip_gan.pth": "https://github.com/Rudrabha/Wav2Lip/releases/download/v1.0/wav2lip_gan.pth",
        }
        
        try:
            import requests
            
            for model_name, url in models.items():
                model_path = self.weights_dir / model_name
                if model_path.exists():
                    logger.info(f"Model already exists: {model_name}")
                    continue
                
                logger.info(f"Downloading: {model_name}")
                response = requests.get(url, stream=True)
                response.raise_for_status()
                
                with open(model_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                logger.info(f"Downloaded: {model_name}")
            
            return True
            
        except ImportError:
            logger.error("requests library required. Install with: pip install requests")
            return False
        except Exception as e:
            logger.error(f"Failed to download models: {e}")
            logger.info(
                "Please download models manually from:\n"
                "https://github.com/Rudrabha/Wav2Lip\n"
                f"Place them in: {self.weights_dir}"
            )
            return False


class MuseTalkLipSyncer:
    """
    Alternative lip sync using MuseTalk (higher quality but slower).
    
    MuseTalk provides more natural lip movements but requires more processing time.
    """
    
    def __init__(
        self,
        device: str = "auto",
        output_dir: Optional[str] = None
    ):
        """
        Initialize MuseTalk LipSyncer.
        
        Args:
            device: Device to run on
            output_dir: Directory for output files
        """
        self.device = device
        self.output_dir = Path(output_dir) if output_dir else Path("output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def sync(
        self,
        video_path: str,
        audio_path: str,
        output_path: Optional[str] = None
    ) -> LipSyncResult:
        """
        Apply lip sync using MuseTalk.
        
        Args:
            video_path: Path to input video
            audio_path: Path to dubbed audio
            output_path: Path for output video
            
        Returns:
            LipSyncResult
        """
        try:
            import musetalk
        except ImportError:
            logger.error(
                "MuseTalk not installed. Install with: pip install musetalk\n"
                "See: https://github.com/TMElyralab/MuseTalk"
            )
            raise ImportError("MuseTalk not available")
        
        # MuseTalk implementation would go here
        # This is a placeholder for the actual implementation
        
        logger.warning("MuseTalk implementation pending")
        
        return LipSyncResult(
            output_path="",
            video_path=video_path,
            audio_path=audio_path,
            duration=0,
            success=False,
            message="MuseTalk implementation pending"
        )
