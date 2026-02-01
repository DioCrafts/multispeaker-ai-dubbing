"""
API-based Translation modules - DeepL, OpenAI, Google Translate
"""

import os
from typing import List, Optional
import logging

from dubbing.translation.base import BaseTranslator, LANGUAGE_CODES, TTS_LANGUAGES

logger = logging.getLogger(__name__)


class DeepLTranslator(BaseTranslator):
    """Translation using DeepL API (high quality, requires API key)."""
    
    # DeepL language codes
    DEEPL_CODES = {
        "en": "EN",
        "es": "ES",
        "fr": "FR",
        "de": "DE",
        "it": "IT",
        "pt": "PT-PT",
        "pt-br": "PT-BR",
        "ru": "RU",
        "zh": "ZH",
        "ja": "JA",
        "ko": "KO",
        "nl": "NL",
        "pl": "PL",
        "tr": "TR",
        "uk": "UK",
        "cs": "CS",
        "da": "DA",
        "el": "EL",
        "fi": "FI",
        "hu": "HU",
        "id": "ID",
        "nb": "NB",
        "ro": "RO",
        "sk": "SK",
        "sv": "SV",
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize DeepL Translator.
        
        Args:
            api_key: DeepL API key (or set DEEPL_API_KEY env var)
        """
        self.api_key = api_key or os.environ.get("DEEPL_API_KEY")
        self._translator = None
    
    def _get_translator(self):
        """Get or create DeepL translator."""
        if self._translator is not None:
            return self._translator
        
        if not self.api_key:
            raise ValueError(
                "DeepL API key required. Set DEEPL_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        try:
            import deepl
        except ImportError:
            raise ImportError("deepl package required. Install with: pip install deepl")
        
        self._translator = deepl.Translator(self.api_key)
        return self._translator
    
    def _get_deepl_code(self, lang_code: str) -> str:
        """Convert to DeepL language code."""
        return self.DEEPL_CODES.get(lang_code.lower(), lang_code.upper())
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate text using DeepL."""
        translator = self._get_translator()
        
        if not text.strip():
            return text
        
        result = translator.translate_text(
            text,
            source_lang=self._get_deepl_code(source_lang),
            target_lang=self._get_deepl_code(target_lang)
        )
        
        return result.text
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str
    ) -> List[str]:
        """Batch translate using DeepL."""
        translator = self._get_translator()
        
        if not texts:
            return []
        
        # Filter empty texts
        non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
        non_empty_texts = [texts[i] for i in non_empty_indices]
        
        if not non_empty_texts:
            return texts
        
        results = translator.translate_text(
            non_empty_texts,
            source_lang=self._get_deepl_code(source_lang),
            target_lang=self._get_deepl_code(target_lang)
        )
        
        # Reconstruct with empty texts preserved
        final_results = list(texts)
        for i, result in zip(non_empty_indices, results):
            final_results[i] = result.text
        
        return final_results


class OpenAITranslator(BaseTranslator):
    """Translation using OpenAI GPT API (flexible, requires API key)."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize OpenAI Translator.
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: OpenAI model to use
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self._client = None
    
    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is not None:
            return self._client
        
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")
        
        self._client = OpenAI(api_key=self.api_key)
        return self._client
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate text using OpenAI."""
        client = self._get_client()
        
        if not text.strip():
            return text
        
        # Language names for better prompt
        lang_names = {
            "en": "English", "es": "Spanish", "fr": "French",
            "de": "German", "it": "Italian", "pt": "Portuguese",
            "ru": "Russian", "zh": "Chinese", "ja": "Japanese",
            "ko": "Korean", "ar": "Arabic", "hi": "Hindi"
        }
        
        src_name = lang_names.get(source_lang, source_lang)
        tgt_name = lang_names.get(target_lang, target_lang)
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are a professional translator. Translate the following text "
                        f"from {src_name} to {tgt_name}. Maintain the original tone, style, "
                        f"and meaning. Only output the translation, nothing else."
                    )
                },
                {"role": "user", "content": text}
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content.strip()
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str
    ) -> List[str]:
        """Batch translate using OpenAI."""
        # OpenAI doesn't have native batch, translate one by one
        # Could optimize with async or combining texts
        return [self.translate(t, source_lang, target_lang) for t in texts]


class GoogleTranslator(BaseTranslator):
    """Translation using Google Translate (free, no API key needed)."""
    
    def __init__(self):
        """Initialize Google Translator."""
        self._translator = None
    
    def _get_translator(self):
        """Get or create translator."""
        if self._translator is not None:
            return self._translator
        
        try:
            from googletrans import Translator
        except ImportError:
            raise ImportError(
                "googletrans package required. Install with: pip install googletrans==4.0.0-rc1"
            )
        
        self._translator = Translator()
        return self._translator
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate text using Google Translate."""
        translator = self._get_translator()
        
        if not text.strip():
            return text
        
        result = translator.translate(text, src=source_lang, dest=target_lang)
        return result.text
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str
    ) -> List[str]:
        """Batch translate using Google Translate."""
        translator = self._get_translator()
        
        if not texts:
            return []
        
        # Filter empty texts
        results = []
        for text in texts:
            if not text.strip():
                results.append(text)
            else:
                result = translator.translate(text, src=source_lang, dest=target_lang)
                results.append(result.text)
        
        return results
