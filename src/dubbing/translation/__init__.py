"""
Translation modules
"""

from dubbing.translation.base import (
    Translator,
    TranslationResult,
    TranslationSegment,
    BaseTranslator,
    LANGUAGE_CODES,
    TTS_LANGUAGES
)
from dubbing.translation.nllb import NLLBTranslator

__all__ = [
    "Translator",
    "TranslationResult",
    "TranslationSegment",
    "BaseTranslator",
    "NLLBTranslator",
    "LANGUAGE_CODES",
    "TTS_LANGUAGES"
]
