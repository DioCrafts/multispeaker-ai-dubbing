"""
NLLB Translation module - Local translation using Meta's NLLB model
"""

from typing import List, Optional
import logging

from dubbing.translation.base import BaseTranslator, LANGUAGE_CODES

logger = logging.getLogger(__name__)


class NLLBTranslator(BaseTranslator):
    """
    Translation using Meta's NLLB (No Language Left Behind) model.
    Supports 200+ languages with local inference.
    """
    
    # Available models (smaller = faster, larger = better quality)
    MODELS = {
        "small": "facebook/nllb-200-distilled-600M",
        "medium": "facebook/nllb-200-1.3B",
        "large": "facebook/nllb-200-3.3B",
    }
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "auto",
        use_mlx: bool = True
    ):
        """
        Initialize NLLB Translator.
        
        Args:
            model_name: Model name or size (small, medium, large)
            device: Device to use (auto, cpu, mps, cuda)
            use_mlx: Whether to try MLX version first (Apple Silicon)
        """
        self.model_name = self.MODELS.get(model_name, model_name) or self.MODELS["small"]
        self.device = device
        self.use_mlx = use_mlx
        
        self._model = None
        self._tokenizer = None
        self._using_mlx = False
    
    def _load_model(self):
        """Lazy load the translation model."""
        if self._model is not None:
            return
        
        # Try MLX first for Apple Silicon
        if self.use_mlx:
            try:
                self._load_mlx_model()
                return
            except Exception as e:
                logger.warning(f"MLX not available, falling back to transformers: {e}")
        
        self._load_transformers_model()
    
    def _load_mlx_model(self):
        """Load model using MLX (Apple Silicon optimized)."""
        try:
            from mlx_lm import load
            
            # MLX community models
            mlx_model_map = {
                "facebook/nllb-200-distilled-600M": "mlx-community/nllb-200-distilled-600M",
            }
            
            mlx_model_name = mlx_model_map.get(self.model_name, self.model_name)
            
            logger.info(f"Loading MLX NLLB model: {mlx_model_name}")
            self._model, self._tokenizer = load(mlx_model_name)
            self._using_mlx = True
            logger.info("MLX NLLB model loaded")
            
        except ImportError:
            raise ImportError("mlx-lm required for MLX. Install with: pip install mlx-lm")
    
    def _load_transformers_model(self):
        """Load model using Hugging Face Transformers."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import torch
        except ImportError:
            raise ImportError(
                "transformers required. Install with: pip install transformers sentencepiece"
            )
        
        logger.info(f"Loading NLLB model: {self.model_name}")
        
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        
        # Move to device
        if self.device == "auto":
            import torch
            if torch.backends.mps.is_available():
                self._model = self._model.to("mps")
            elif torch.cuda.is_available():
                self._model = self._model.to("cuda")
        elif self.device in ["mps", "cuda"]:
            self._model = self._model.to(self.device)
        
        self._using_mlx = False
        logger.info("NLLB model loaded")
    
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """
        Translate text from source to target language.
        
        Args:
            text: Text to translate
            source_lang: Source language code (ISO 639-1 or NLLB)
            target_lang: Target language code
            
        Returns:
            Translated text
        """
        self._load_model()
        
        if not text.strip():
            return text
        
        # Convert to NLLB codes if needed
        src_code = self.get_nllb_code(source_lang)
        tgt_code = self.get_nllb_code(target_lang)
        
        if self._using_mlx:
            return self._translate_mlx(text, src_code, tgt_code)
        else:
            return self._translate_transformers(text, src_code, tgt_code)
    
    def _translate_mlx(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate using MLX."""
        from mlx_lm import generate
        
        # Format prompt for translation
        prompt = f"Translate from {source_lang} to {target_lang}: {text}"
        
        result = generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=len(text) * 2
        )
        
        return result.strip()
    
    def _translate_transformers(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> str:
        """Translate using Hugging Face Transformers."""
        # Set source language
        self._tokenizer.src_lang = source_lang
        
        # Tokenize
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Move inputs to same device as model
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate translation
        forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(target_lang)
        
        outputs = self._model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=512,
            num_beams=5,
            early_stopping=True
        )
        
        # Decode
        translated = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return translated
    
    def translate_batch(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str
    ) -> List[str]:
        """
        Translate multiple texts.
        
        Args:
            texts: List of texts to translate
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            List of translated texts
        """
        self._load_model()
        
        if not texts:
            return []
        
        # Convert to NLLB codes
        src_code = self.get_nllb_code(source_lang)
        tgt_code = self.get_nllb_code(target_lang)
        
        if self._using_mlx:
            # MLX: translate one by one (no batch support yet)
            return [self._translate_mlx(t, src_code, tgt_code) for t in texts]
        
        # Transformers: batch processing
        return self._translate_batch_transformers(texts, src_code, tgt_code)
    
    def _translate_batch_transformers(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        batch_size: int = 8
    ) -> List[str]:
        """Batch translate using Transformers."""
        results = []
        
        self._tokenizer.src_lang = source_lang
        forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(target_lang)
        device = next(self._model.parameters()).device
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            inputs = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            outputs = self._model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=512,
                num_beams=5,
                early_stopping=True
            )
            
            translated = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)
            results.extend(translated)
        
        return results
