import torch
import pytest
from src.models.diffusion import VideoDiffusionModel, SinusoidalPositionalEmbedding

def test_sinusoidal_embedding():
    embed = SinusoidalPositionalEmbedding(dim=64)
    t = torch.tensor([1, 10, 100])
    output = embed(t)
    
    assert output.shape == (3, 64)
    assert not torch.isnan(output).any()

def test_diffusion_model():
    model = VideoDiffusionModel(
        in_channels=3,
        model_channels=32,
        out_channels=3
    )
    
    # Test forward pass
    x = torch.randn(2, 3, 8, 32, 32)  # (B, C, T, H, W)
    t = torch.tensor([10, 20])
    text_emb = torch.randn(2, 77, 512)
    
    output = model(x, t, text_emb)
    
    assert output.shape == x.shape
    assert not torch.isnan(output).any()

def test_diffusion_model_no_text():
    model = VideoDiffusionModel(
        in_channels=3,
        model_channels=32,
        out_channels=3
    )
    
    # Test without text embeddings
    x = torch.randn(2, 3, 8, 32, 32)
    t = torch.tensor([10, 20])
    
    output = model(x, t)
    
    assert output.shape == x.shape
    assert not torch.isnan(output).any()

if __name__ == "__main__":
    test_sinusoidal_embedding()
    test_diffusion_model()
    test_diffusion_model_no_text()
    print("All tests passed!")