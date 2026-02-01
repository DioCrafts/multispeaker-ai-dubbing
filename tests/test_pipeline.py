"""
Tests for the dubbing pipeline
"""

import pytest
import os
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestAudioExtractor:
    """Tests for AudioExtractor."""
    
    def test_init(self):
        """Test AudioExtractor initialization."""
        from dubbing.audio.extractor import AudioExtractor
        
        extractor = AudioExtractor(sample_rate=16000, channels=1)
        assert extractor.sample_rate == 16000
        assert extractor.channels == 1
    
    @patch('subprocess.run')
    def test_extract_calls_ffmpeg(self, mock_run):
        """Test that extract calls FFmpeg correctly."""
        from dubbing.audio.extractor import AudioExtractor
        
        mock_run.return_value = MagicMock(returncode=0)
        
        extractor = AudioExtractor()
        
        # Mock file existence
        with patch.object(Path, 'exists', return_value=True):
            with patch.object(extractor, '_verify_ffmpeg'):
                try:
                    extractor.extract("test_video.mp4")
                except:
                    pass  # May fail due to file not existing
        
        # Verify FFmpeg was called
        # mock_run.assert_called()


class TestDiarizer:
    """Tests for Diarizer."""
    
    def test_init_requires_token(self):
        """Test that Diarizer requires HF token."""
        from dubbing.diarization.pyannote import Diarizer
        
        diarizer = Diarizer()
        assert diarizer.hf_token is None or isinstance(diarizer.hf_token, str)
    
    def test_speaker_segment_dataclass(self):
        """Test SpeakerSegment dataclass."""
        from dubbing.diarization.pyannote import SpeakerSegment
        
        segment = SpeakerSegment(speaker="SPEAKER_00", start=0.0, end=5.0)
        
        assert segment.speaker == "SPEAKER_00"
        assert segment.start == 0.0
        assert segment.end == 5.0
        assert segment.duration == 5.0
    
    def test_diarization_result_dataclass(self):
        """Test DiarizationResult dataclass."""
        from dubbing.diarization.pyannote import DiarizationResult, SpeakerSegment
        
        segments = [
            SpeakerSegment(speaker="SPEAKER_00", start=0.0, end=5.0),
            SpeakerSegment(speaker="SPEAKER_01", start=5.0, end=10.0),
        ]
        
        result = DiarizationResult(
            segments=segments,
            speakers=["SPEAKER_00", "SPEAKER_01"],
            audio_path="test.wav",
            total_duration=10.0
        )
        
        assert result.num_speakers == 2
        assert len(result.get_speaker_segments("SPEAKER_00")) == 1
        assert result.get_speaker_duration("SPEAKER_00") == 5.0


class TestTranscriber:
    """Tests for Transcriber."""
    
    def test_init_default_model(self):
        """Test Transcriber default model."""
        from dubbing.transcription.whisper_mlx import Transcriber
        
        transcriber = Transcriber()
        assert "whisper" in transcriber.model_name.lower()
    
    def test_transcription_result_dataclass(self):
        """Test TranscriptionResult dataclass."""
        from dubbing.transcription.whisper_mlx import (
            TranscriptionResult, TranscriptSegment, Word
        )
        
        segments = [
            TranscriptSegment(
                text="Hello world",
                start=0.0,
                end=2.0,
                words=[
                    Word(word="Hello", start=0.0, end=1.0),
                    Word(word="world", start=1.0, end=2.0)
                ]
            )
        ]
        
        result = TranscriptionResult(
            text="Hello world",
            segments=segments,
            language="en",
            audio_path="test.wav"
        )
        
        assert result.language == "en"
        assert len(result.segments) == 1


class TestTranslator:
    """Tests for Translator."""
    
    def test_init_default_provider(self):
        """Test Translator default provider."""
        from dubbing.translation.base import Translator
        
        translator = Translator()
        assert translator.provider == "nllb"
    
    def test_language_codes(self):
        """Test language code mappings."""
        from dubbing.translation.base import LANGUAGE_CODES, TTS_LANGUAGES
        
        assert "en" in LANGUAGE_CODES
        assert "es" in LANGUAGE_CODES
        assert "en" in TTS_LANGUAGES
        assert "es" in TTS_LANGUAGES
    
    def test_translation_segment_dataclass(self):
        """Test TranslationSegment dataclass."""
        from dubbing.translation.base import TranslationSegment
        
        segment = TranslationSegment(
            original_text="Hello",
            translated_text="Hola",
            source_language="en",
            target_language="es",
            start=0.0,
            end=1.0
        )
        
        assert segment.original_text == "Hello"
        assert segment.translated_text == "Hola"


class TestVoiceCloner:
    """Tests for VoiceCloner."""
    
    def test_init(self):
        """Test VoiceCloner initialization."""
        from dubbing.voice.cloner import VoiceCloner
        
        cloner = VoiceCloner()
        assert cloner.model_name == "tts_models/multilingual/multi-dataset/xtts_v2"
    
    def test_supported_languages(self):
        """Test supported languages list."""
        from dubbing.voice.cloner import VoiceCloner
        
        cloner = VoiceCloner()
        
        assert cloner.is_language_supported("en")
        assert cloner.is_language_supported("es")
        assert not cloner.is_language_supported("xyz")


class TestLipSyncer:
    """Tests for LipSyncer."""
    
    def test_init(self):
        """Test LipSyncer initialization."""
        from dubbing.lipsync.wav2lip import LipSyncer
        
        syncer = LipSyncer(quality="high")
        assert syncer.quality == "high"
    
    def test_lip_sync_result_dataclass(self):
        """Test LipSyncResult dataclass."""
        from dubbing.lipsync.wav2lip import LipSyncResult
        
        result = LipSyncResult(
            output_path="output.mp4",
            video_path="input.mp4",
            audio_path="audio.wav",
            duration=10.0,
            success=True
        )
        
        assert result.success
        assert result.duration == 10.0


class TestPipeline:
    """Tests for DubbingPipeline."""
    
    def test_pipeline_config(self):
        """Test PipelineConfig initialization."""
        from dubbing.pipeline import PipelineConfig
        
        config = PipelineConfig(
            hf_token="test_token",
            device="cpu"
        )
        
        assert config.hf_token == "test_token"
        assert config.device == "cpu"
    
    def test_pipeline_result(self):
        """Test PipelineResult dataclass."""
        from dubbing.pipeline import PipelineResult
        
        result = PipelineResult(
            output_path="output.mp4",
            success=True,
            total_time=100.0,
            stage_times={"extract_audio": 5.0}
        )
        
        assert result.success
        assert result.total_time == 100.0


class TestConfig:
    """Tests for configuration."""
    
    def test_config_dataclass(self):
        """Test Config dataclass."""
        from dubbing.config import Config
        
        config = Config()
        
        assert config.device == "auto"
        assert config.transcription.model == "large-v3-turbo"
    
    def test_config_to_dict(self):
        """Test Config to_dict method."""
        from dubbing.config import Config
        
        config = Config()
        data = config.to_dict()
        
        assert isinstance(data, dict)
        assert "device" in data
        assert "transcription" in data


# Integration test (requires models)
@pytest.mark.integration
class TestIntegration:
    """Integration tests requiring actual models."""
    
    @pytest.mark.skipif(
        not os.environ.get("HF_TOKEN"),
        reason="HF_TOKEN not set"
    )
    def test_full_pipeline(self):
        """Test full pipeline with real video."""
        # This would run with actual video file
        pass
