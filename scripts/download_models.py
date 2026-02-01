#!/usr/bin/env python3
"""
Download required model weights for the dubbing pipeline.

This script downloads:
- Wav2Lip model weights (for lip sync)

Usage:
    python scripts/download_models.py

Note: 
- PyAnnote models are downloaded automatically via HuggingFace
- MLX Whisper models are downloaded on first use
- XTTS models are downloaded on first use
"""

import os
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def download_wav2lip_models(weights_dir: Path):
    """Download Wav2Lip model weights."""
    import requests
    from tqdm import tqdm
    
    models = {
        "wav2lip.pth": {
            "url": "https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/Eb3LEzbfuKlJiR600lQWRxgBIY27JZg80f7V9ber1kMXoQ?download=1",
            "description": "Wav2Lip standard model"
        },
        "wav2lip_gan.pth": {
            "url": "https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/EdjI7bZlgApMqsVoEUUXpLsBxqXbn5z8VTmoxp55YNDcIA?download=1",
            "description": "Wav2Lip GAN model (better quality)"
        }
    }
    
    weights_dir.mkdir(parents=True, exist_ok=True)
    
    for model_name, info in models.items():
        model_path = weights_dir / model_name
        
        if model_path.exists():
            logger.info(f"✓ {model_name} already exists")
            continue
        
        logger.info(f"Downloading {model_name}...")
        logger.info(f"  {info['description']}")
        
        try:
            response = requests.get(info["url"], stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(model_path, 'wb') as f:
                with tqdm(total=total_size, unit='iB', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        size = f.write(chunk)
                        pbar.update(size)
            
            logger.info(f"✓ Downloaded {model_name}")
            
        except Exception as e:
            logger.error(f"✗ Failed to download {model_name}: {e}")
            logger.info(f"  Manual download: https://github.com/Rudrabha/Wav2Lip")
            if model_path.exists():
                os.remove(model_path)


def download_face_detection_model(weights_dir: Path):
    """Download face detection model for Wav2Lip."""
    import requests
    from tqdm import tqdm
    
    model_path = weights_dir / "s3fd.pth"
    
    if model_path.exists():
        logger.info("✓ Face detection model already exists")
        return
    
    url = "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"
    
    logger.info("Downloading face detection model...")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(model_path, 'wb') as f:
            with tqdm(total=total_size, unit='iB', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    size = f.write(chunk)
                    pbar.update(size)
        
        logger.info("✓ Downloaded face detection model")
        
    except Exception as e:
        logger.error(f"✗ Failed to download face detection model: {e}")


def verify_dependencies():
    """Verify required dependencies are installed."""
    logger.info("\nVerifying dependencies...")
    
    dependencies = [
        ("requests", "requests"),
        ("tqdm", "tqdm"),
        ("torch", "torch"),
        ("pydub", "pydub"),
    ]
    
    missing = []
    for name, package in dependencies:
        try:
            __import__(name)
            logger.info(f"  ✓ {package}")
        except ImportError:
            logger.info(f"  ✗ {package} (missing)")
            missing.append(package)
    
    if missing:
        logger.warning(f"\nMissing packages: {', '.join(missing)}")
        logger.info("Install with: pip install " + " ".join(missing))
        return False
    
    return True


def main():
    """Main download function."""
    logger.info("=" * 60)
    logger.info("Model Download Script for Video Dubbing Pipeline")
    logger.info("=" * 60)
    
    # Check dependencies
    try:
        import requests
        from tqdm import tqdm
    except ImportError:
        logger.error("Required packages not found.")
        logger.info("Install with: pip install requests tqdm")
        sys.exit(1)
    
    # Determine weights directory
    project_root = Path(__file__).parent.parent
    weights_dir = project_root / "weights"
    
    logger.info(f"\nWeights directory: {weights_dir}")
    
    # Download models
    logger.info("\n--- Downloading Wav2Lip Models ---")
    download_wav2lip_models(weights_dir)
    
    logger.info("\n--- Downloading Face Detection Model ---")
    download_face_detection_model(weights_dir)
    
    # Verify
    verify_dependencies()
    
    logger.info("\n" + "=" * 60)
    logger.info("Download complete!")
    logger.info("=" * 60)
    
    logger.info("\nNote: Other models (Whisper, PyAnnote, XTTS) will be")
    logger.info("downloaded automatically on first use.")
    
    logger.info("\nNext steps:")
    logger.info("1. Set HF_TOKEN environment variable")
    logger.info("2. Accept PyAnnote terms at:")
    logger.info("   https://huggingface.co/pyannote/speaker-diarization-3.1")
    logger.info("3. Run: dubbing process video.mp4 --target-lang es")


if __name__ == "__main__":
    main()
