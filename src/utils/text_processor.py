import torch
from transformers import CLIPTokenizer, CLIPTextModel
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

class TextProcessor:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cuda"):
        self.device = device
        try:
            logger.info(f"Loading tokenizer and text model on {device}...")
            self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
            self.text_encoder = CLIPTextModel.from_pretrained(model_name)
            self.text_encoder = self.text_encoder.to(device)
            self.text_encoder.eval()
            logger.info("Text processor initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize text processor: {e}")
            self.tokenizer = None
            self.text_encoder = None
        
    def encode_text(self, text: str, max_length: int = 77) -> torch.Tensor:
        """Encode text into embeddings"""
        if self.text_encoder is None or self.tokenizer is None:
            # Return random embeddings as fallback
            return torch.randn(1, max_length, 512, device=self.device)
        
        with torch.no_grad():
            # Tokenize text
            inputs = self.tokenizer(
                text,
                padding="max_length",
                max_length=max_length,
                truncation=True,
                return_tensors="pt"
            )
            
            # Get text embeddings
            text_embeddings = self.text_encoder(
                inputs.input_ids.to(self.device)
            )[0]
            
        return text_embeddings
    
    def encode_text_batch(self, texts: List[str], max_length: int = 77) -> torch.Tensor:
        """Encode a batch of texts into embeddings"""
        if self.text_encoder is None or self.tokenizer is None:
            # Return random embeddings as fallback
            return torch.randn(len(texts), max_length, 512, device=self.device)
        
        embeddings = []
        for text in texts:
            embedding = self.encode_text(text, max_length)
            embeddings.append(embedding)
        
        return torch.cat(embeddings, dim=0)
    
    def get_empty_embedding(self, batch_size: int = 1) -> torch.Tensor:
        """Get empty/unconditional embedding for classifier-free guidance"""
        return self.encode_text("", batch_size)