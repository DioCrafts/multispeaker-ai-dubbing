"""
Main Dubbing Pipeline - Integrates all components for end-to-end video dubbing.
"""

import os
import time
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
import logging
import json

from dubbing.audio.extractor import AudioExtractor
from dubbing.audio.merger import AudioMerger
from dubbing.audio.processor import AudioProcessor
from dubbing.diarization.pyannote import Diarizer, DiarizationResult
from dubbing.transcription.whisper_mlx import Transcriber, TranscriptionResult
from dubbing.translation.base import Translator, TranslationResult
from dubbing.voice.cloner import VoiceCloner, VoiceCloningResult
from dubbing.lipsync.wav2lip import LipSyncer, LipSyncResult

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the dubbing pipeline."""
    hf_token: Optional[str] = None
    device: str = "auto"
    whisper_model: str = "large-v3-turbo"
    source_language: Optional[str] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    translation_provider: str = "nllb"
    translation_model: Optional[str] = None
    translation_api_key: Optional[str] = None
    tts_model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    speaker_sample_duration: float = 10.0
    lipsync_quality: str = "high"
    output_dir: str = "output"
    temp_dir: str = "temp"
    cache_dir: str = "cache"
    weights_dir: str = "weights"
    apply_lip_sync: bool = True
    adjust_audio_speed: bool = True
    preprocess_audio: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "whisper_model": self.whisper_model,
            "translation_provider": self.translation_provider,
            "tts_model": self.tts_model,
            "apply_lip_sync": self.apply_lip_sync
        }


@dataclass
class PipelineResult:
    """Result from the dubbing pipeline."""
    output_path: str
    success: bool
    total_time: float
    stage_times: Dict[str, float] = field(default_factory=dict)
    diarization: Optional[DiarizationResult] = None
    transcription: Optional[TranscriptionResult] = None
    translation: Optional[TranslationResult] = None
    voice_cloning: Optional[VoiceCloningResult] = None
    lip_sync: Optional[LipSyncResult] = None
    source_language: str = ""
    target_language: str = ""
    num_speakers: int = 0
    video_duration: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "success": self.success,
            "total_time": self.total_time,
            "stage_times": self.stage_times,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "num_speakers": self.num_speakers,
            "video_duration": self.video_duration,
            "error": self.error
        }

    def save_report(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


class DubbingPipeline:
    """Main pipeline for automatic video dubbing with AI."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        hf_token: Optional[str] = None,
        device: str = "auto"
    ):
        self.config = config or PipelineConfig(
            hf_token=hf_token or os.environ.get("HF_TOKEN"),
            device=device
        )
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.temp_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.cache_dir).mkdir(parents=True, exist_ok=True)

        self._extractor = None
        self._diarizer = None
        self._transcriber = None
        self._translator = None
        self._voice_cloner = None
        self._lip_syncer = None
        self._audio_merger = None
        self._audio_processor = None

    @property
    def extractor(self) -> AudioExtractor:
        if self._extractor is None:
            self._extractor = AudioExtractor(output_dir=self.config.temp_dir)
        return self._extractor

    @property
    def diarizer(self) -> Diarizer:
        if self._diarizer is None:
            self._diarizer = Diarizer(
                hf_token=self.config.hf_token,
                device=self.config.device,
                min_speakers=self.config.min_speakers,
                max_speakers=self.config.max_speakers,
                output_dir=os.path.join(self.config.temp_dir, "samples")
            )
        return self._diarizer

    @property
    def transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = Transcriber(
                model_name=self.config.whisper_model,
                language=self.config.source_language,
                device=self.config.device
            )
        return self._transcriber

    @property
    def translator(self) -> Translator:
        if self._translator is None:
            self._translator = Translator(
                provider=self.config.translation_provider,
                model_name=self.config.translation_model,
                api_key=self.config.translation_api_key,
                device=self.config.device
            )
        return self._translator

    @property
    def voice_cloner(self) -> VoiceCloner:
        if self._voice_cloner is None:
            self._voice_cloner = VoiceCloner(
                model_name=self.config.tts_model,
                device=self.config.device,
                output_dir=os.path.join(self.config.temp_dir, "tts")
            )
        return self._voice_cloner

    @property
    def lip_syncer(self) -> LipSyncer:
        if self._lip_syncer is None:
            self._lip_syncer = LipSyncer(
                quality=self.config.lipsync_quality,
                weights_dir=self.config.weights_dir,
                output_dir=self.config.output_dir,
                cache_dir=self.config.cache_dir,
                device=self.config.device
            )
        return self._lip_syncer

    @property
    def audio_merger(self) -> AudioMerger:
        if self._audio_merger is None:
            self._audio_merger = AudioMerger(output_dir=self.config.temp_dir)
        return self._audio_merger

    @property
    def audio_processor(self) -> AudioProcessor:
        if self._audio_processor is None:
            self._audio_processor = AudioProcessor(output_dir=self.config.temp_dir)
        return self._audio_processor

    def process(
        self,
        video_path: str,
        target_language: str,
        output_path: Optional[str] = None,
        source_language: Optional[str] = None,
        num_speakers: Optional[int] = None
    ) -> PipelineResult:
        """Process video through complete dubbing pipeline."""
        start_time = time.time()
        stage_times = {}

        video_path = Path(video_path)
        if not video_path.exists():
            return PipelineResult(
                output_path="",
                success=False,
                total_time=0,
                error=f"Video file not found: {video_path}"
            )

        if output_path is None:
            output_path = Path(self.config.output_dir) / f"{video_path.stem}_{target_language}.mp4"

        logger.info(f"\n{'='*60}")
        logger.info(f"🎬 Processing: {video_path.name}")
        logger.info(f"🌍 Target language: {target_language}")
        logger.info(f"{'='*60}\n")

        try:
            # Stage 1: Extract audio
            stage_start = time.time()
            logger.info("📼 Stage 1/6: Extracting audio...")
            audio_path = self.extractor.extract(str(video_path))
            video_duration = self.extractor.get_duration(str(video_path))
            stage_times["extract_audio"] = time.time() - stage_start

            if self.config.preprocess_audio:
                audio_path = self.audio_processor.normalize(audio_path)

            # Stage 2: Diarize speakers
            stage_start = time.time()
            logger.info("🎙️ Stage 2/6: Separating speakers...")
            diarization_result = self.diarizer.process(audio_path, num_speakers=num_speakers)
            diarization_result = self.diarizer.merge_short_segments(diarization_result)
            stage_times["diarization"] = time.time() - stage_start

            # Stage 3: Transcribe
            stage_start = time.time()
            logger.info("📝 Stage 3/6: Transcribing audio...")
            transcription_result = self.transcriber.process(audio_path)
            transcription_result = self.transcriber.align_with_speakers(
                transcription_result, diarization_result
            )
            stage_times["transcription"] = time.time() - stage_start

            detected_language = transcription_result.language
            source_lang = source_language or detected_language

            # Stage 4: Translate
            stage_start = time.time()
            logger.info("🌍 Stage 4/6: Translating...")
            translation_result = self.translator.translate(
                transcription_result,
                target_lang=target_language,
                source_lang=source_lang
            )
            stage_times["translation"] = time.time() - stage_start

            speaker_samples = self.diarizer.extract_speaker_samples(
                audio_path,
                diarization_result,
                sample_duration=self.config.speaker_sample_duration
            )

            # Stage 5: Voice cloning and synthesis
            stage_start = time.time()
            logger.info("🗣️ Stage 5/6: Synthesizing voices...")
            voice_result = self.voice_cloner.synthesize(
                translation_result,
                speaker_samples,
                language=target_language
            )

            if self.config.adjust_audio_speed:
                voice_result = self.voice_cloner.adjust_duration(voice_result)
            stage_times["voice_cloning"] = time.time() - stage_start

            merged_audio_path = self.audio_merger.merge_segments(
                [s.to_dict() for s in voice_result.segments],
                total_duration=video_duration
            )

            # Stage 6: Lip sync
            stage_start = time.time()
            if self.config.apply_lip_sync:
                logger.info("👄 Stage 6/6: Applying lip sync...")
                lip_sync_result = self.lip_syncer.sync(
                    str(video_path),
                    merged_audio_path,
                    str(output_path)
                )
            else:
                logger.info("📹 Stage 6/6: Replacing audio...")
                final_output = self.audio_merger.replace_audio_in_video(
                    str(video_path),
                    merged_audio_path,
                    str(output_path)
                )
                lip_sync_result = LipSyncResult(
                    output_path=final_output,
                    video_path=str(video_path),
                    audio_path=merged_audio_path,
                    duration=video_duration,
                    success=True,
                    message="Audio replaced (lip sync disabled)"
                )
            stage_times["lip_sync"] = time.time() - stage_start

            total_time = time.time() - start_time

            logger.info(f"\n{'='*60}")
            logger.info(f"🎉 Processing complete!")
            logger.info(f"⏱️ Total time: {total_time:.1f}s")
            logger.info(f"📁 Output: {output_path}")
            logger.info(f"{'='*60}\n")

            return PipelineResult(
                output_path=str(output_path),
                success=lip_sync_result.success,
                total_time=total_time,
                stage_times=stage_times,
                diarization=diarization_result,
                transcription=transcription_result,
                translation=translation_result,
                voice_cloning=voice_result,
                lip_sync=lip_sync_result,
                source_language=source_lang,
                target_language=target_language,
                num_speakers=diarization_result.num_speakers,
                video_duration=video_duration
            )

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return PipelineResult(
                output_path="",
                success=False,
                total_time=time.time() - start_time,
                stage_times=stage_times,
                error=str(e)
            )

    def transcribe_only(self, video_path: str, output_path: Optional[str] = None) -> TranscriptionResult:
        audio_path = self.extractor.extract(video_path)
        result = self.transcriber.process(audio_path)
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        return result

    def diarize_only(self, video_path: str, output_path: Optional[str] = None) -> DiarizationResult:
        audio_path = self.extractor.extract(video_path)
        result = self.diarizer.process(audio_path)
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        return result
