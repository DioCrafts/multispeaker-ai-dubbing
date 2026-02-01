"""
Translation module - Base interface and utilities
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


# Language codes supported by common translation systems
LANGUAGE_CODES = {
    # ISO 639-1 to NLLB codes mapping
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "zh": "zho_Hans",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "tr": "tur_Latn",
    "pl": "pol_Latn",
    "nl": "nld_Latn",
    "sv": "swe_Latn",
    "da": "dan_Latn",
    "no": "nob_Latn",
    "fi": "fin_Latn",
    "cs": "ces_Latn",
    "hu": "hun_Latn",
    "ro": "ron_Latn",
    "bg": "bul_Cyrl",
    "uk": "ukr_Cyrl",
    "el": "ell_Grek",
    "he": "heb_Hebr",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
}

# TTS supported languages (XTTS-v2)
TTS_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", 
    "ru", "nl", "cs", "ar", "zh", "ja", "hu", "ko", "hi"
]


@dataclass
class TranslationSegment:
    """Represents a translated segment."""
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    start: float
    end: float
    speaker: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker
        }


@dataclass
class TranslationResult:
    """Result from translation."""
    segments: List[TranslationSegment]
    source_language: str
    target_language: str
    
    @property
    def full_text(self) -> str:
        return " ".join(s.translated_text for s in self.segments)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_language": self.source_language,
            "target_language": self.target_language,
            "full_text": self.full_text,
            "segments": [s.to_dict() for s in self.segments]
        }
    
    def get_segments_by_speaker(self, speaker: str) -> List[TranslationSegment]:
        return [s for s in self.segments if s.speaker == speaker]


class BaseTranslator(ABC):
    """Abstract base class for translators."""
    
    @abstractmethod
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate text from source to target language."""
        pass
    
    @abstractmethod
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str
    ) -> List[str]:
        """Translate multiple texts."""
        pass
    
    def get_nllb_code(self, lang_code: str) -> str:
        """Convert ISO 639-1 code to NLLB code."""
        return LANGUAGE_CODES.get(lang_code, lang_code)
    
    def is_tts_supported(self, lang_code: str) -> bool:
        """Check if language is supported by TTS."""
        return lang_code in TTS_LANGUAGES


class Translator:
    """Main translator class that manages different translation backends."""
    
    def __init__(
        self,
        provider: str = "nllb",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        device: str = "auto"
    ):
        """
        Initialize Translator.
        
        Args:
            provider: Translation provider (nllb, deepl, openai, google)
            model_name: Model name for local providers
            api_key: API key for cloud providers
            device: Device for local models
        """
        self.provider = provider
        self.model_name = model_name
        self.api_key = api_key
        self.device = device
        self._backend = None
    
    def _get_backend(self) -> BaseTranslator:
        """Get or create the translation backend."""
        if self._backend is not None:
            return self._backend
        
        if self.provider == "nllb":
            from dubbing.translation.nllb import NLLBTranslator
            self._backend = NLLBTranslator(
                model_name=self.model_name,
                device=self.device
            )
        elif self.provider == "deepl":
            from dubbing.translation.api import DeepLTranslator
            self._backend = DeepLTranslator(api_key=self.api_key)
        elif self.provider == "openai":
            from dubbing.translation.api import OpenAITranslator
            self._backend = OpenAITranslator(api_key=self.api_key)
        elif self.provider == "google":
            from dubbing.translation.api import GoogleTranslator
            self._backend = GoogleTranslator()
        else:
            raise ValueError(f"Unknown translation provider: {self.provider}")
        
        return self._backend
    
    def translate(
        self,
        transcription: "TranscriptionResult",
        target_lang: str,
        source_lang: Optional[str] = None
    ) -> TranslationResult:
        """
        Translate transcription to target language.
        
        Args:
            transcription: TranscriptionResult to translate
            target_lang: Target language code
            source_lang: Source language (auto-detected if None)
            
        Returns:
            TranslationResult with translated segments
        """
        from dubbing.transcription.whisper_mlx import TranscriptionResult
        
        backend = self._get_backend()
        source_lang = source_lang or transcription.language
        
        logger.info(f"🌍 Translating from {source_lang} to {target_lang}")
        
        # Check TTS support
        if not backend.is_tts_supported(target_lang):
            logger.warning(
                f"Target language '{target_lang}' may not be supported by TTS. "
                f"Supported: {TTS_LANGUAGES}"
            )
        
        # Collect all texts
        texts = [s.text for s in transcription.segments if s.text.strip()]
        
        # Batch translate
        translated_texts = backend.translate_batch(texts, source_lang, target_lang)
        
        # Build result segments
        segments = []
        text_idx = 0
        
        for orig_seg in transcription.segments:
            if not orig_seg.text.strip():
                continue
            
            segment = TranslationSegment(
                original_text=orig_seg.text,
                translated_text=translated_texts[text_idx],
                source_language=source_lang,
                target_language=target_lang,
                start=orig_seg.start,
                end=orig_seg.end,
                speaker=orig_seg.speaker
            )
            segments.append(segment)
            text_idx += 1
        
        logger.info(f"✅ Translated {len(segments)} segments")
        
        return TranslationResult(
            segments=segments,
            source_language=source_lang,
            target_language=target_lang
        )
    
    def translate_text(
        self,
        text: str,
        target_lang: str,
        source_lang: str = "en"
    ) -> str:
        """
        Translate a single text string.
        
        Args:
            text: Text to translate
            target_lang: Target language code
            source_lang: Source language code
            
        Returns:
            Translated text
        """
        backend = self._get_backend()
        return backend.translate(text, source_lang, target_lang)
