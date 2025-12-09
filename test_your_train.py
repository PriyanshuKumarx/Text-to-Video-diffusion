"""
Test the trained model after 5% training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import math
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from matplotlib import animation
from typing import List

# ==================== REUSE THE SAME COMPONENTS ====================

class Config:
    def __init__(self):
        self.config = {
            'model': {
                'video_length': 16,
                'frame_size': 64,
                'num_diffusion_steps': 50,
            },
            'hardware': {
                'device': 'cuda'
            }
        }
    
    def get(self, key, default=None):
        keys = key.split('/')
        value = self.config
        for k in keys:
            value = value.get(k, {})
        return value if value != {} else default

class VideoUtils:
    @staticmethod
    def normalize_frames(frames: torch.Tensor) -> torch.Tensor:
        return frames * 2 - 1
    
    @staticmethod
    def denormalize_frames(frames: torch.Tensor) -> torch.Tensor:
        return (frames + 1) / 2
    
    @staticmethod
    def tensor_to_numpy(frames: torch.Tensor) -> np.ndarray:
        if len(frames.shape) == 5:
            frames = frames[0]
        frames = frames.detach().cpu()
        frames = VideoUtils.denormalize_frames(frames)
        frames = frames.permute(1, 2, 3, 0)  # (T, H, W, C)
        frames = (frames * 255).numpy().astype(np.uint8)
        return frames
    
    @staticmethod
    def create_gif(frames: np.ndarray, output_path: str, fps: int = 8):
        fig = plt.figure(figsize=(6, 6))
        plt.axis('off')
        
        ims = []
        for frame in frames:
            im = plt.imshow(frame, animated=True)
            ims.append([im])
        
        ani = animation.ArtistAnimation(fig, ims, interval=1000//fps, blit=True)
        ani.save(output_path, writer='pillow', fps=fps)
        plt.close()

class TextProcessor:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.embedding_dim = 256
        
    def encode_text(self, text: str, max_length: int = 77) -> torch.Tensor:
        return torch.randn(1, max_length, self.embedding_dim, device=self.device)

# ==================== DIFFUSION MODEL ====================

class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, time_dim: int = 256):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPositionalEmbedding(dim),
            nn.Linear(dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.time_embed(t)

class ResBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.time_emb_proj = nn.Linear(time_emb_dim, out_channels)
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        device = x.device
        t_emb = t_emb.to(device)
        
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        t_emb = self.time_emb_proj(t_emb)
        h = h + t_emb.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        return h + self.residual_conv(x)

class VideoDiffusionModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 64,
        out_channels: int = 3,
        channel_mult: tuple = (1, 2, 4),
        time_embed_dim: int = 256
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        
        self.time_embed = TimeEmbedding(model_channels, time_embed_dim)
        self.input_conv = nn.Conv3d(in_channels, model_channels, 3, padding=1)
        
        # Down blocks
        self.down_blocks = nn.ModuleList()
        ch = model_channels
        
        self.down_blocks.append(ResBlock3D(ch, ch, time_embed_dim))
        
        for mult in channel_mult:
            out_ch = model_channels * mult
            self.down_blocks.append(ResBlock3D(ch, out_ch, time_embed_dim))
            ch = out_ch
        
        self.middle_block = ResBlock3D(ch, ch, time_embed_dim)
        
        self.up_blocks = nn.ModuleList()
        for mult in reversed(channel_mult):
            out_ch = model_channels * mult
            self.up_blocks.append(ResBlock3D(ch, out_ch, time_embed_dim))
            ch = out_ch
        
        self.up_blocks.append(ResBlock3D(ch, model_channels, time_embed_dim))
        ch = model_channels
        
        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = nn.Conv3d(ch, out_channels, 3, padding=1)
        
    def forward(self, x: torch.Tensor, t: torch.Tensor, text_embeddings=None):
        device = x.device
        t = t.to(device)
        
        t_emb = self.time_embed(t)
        
        if text_embeddings is not None:
            text_embeddings = text_embeddings.to(device)
            text_emb = text_embeddings.mean(dim=1)
            if text_emb.shape[1] != t_emb.shape[1]:
                if not hasattr(self, 'text_proj'):
                    self.text_proj = nn.Linear(text_emb.shape[1], t_emb.shape[1]).to(device)
                text_emb = self.text_proj(text_emb)
            t_emb = t_emb + text_emb
        
        h = self.input_conv(x)
        
        for block in self.down_blocks:
            h = block(h, t_emb)
        
        h = self.middle_block(h, t_emb)
        
        for block in self.up_blocks:
            h = block(h, t_emb)
        
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        
        return h

# ==================== TESTING ====================

def test_model():
    print("Testing Model After 5% Training")
    print("=" * 50)
    
    config = Config()
    device = config.get('hardware/device', 'cuda')
    
    # Load the latest checkpoint
    checkpoint_files = [f for f in os.listdir('checkpoints') if f.startswith('checkpoint_epoch_')]
    if not checkpoint_files:
        print("No checkpoints found! Please train the model first.")
        return
    
    # Get the latest checkpoint
    latest_checkpoint = sorted(checkpoint_files)[-1]
    checkpoint_path = os.path.join('checkpoints', latest_checkpoint)
    
    print(f"Loading checkpoint: {latest_checkpoint}")
    
    # Load model
    model = VideoDiffusionModel(
        in_channels=3,
        model_channels=64,
        out_channels=3,
        channel_mult=(1, 2, 4)
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Checkpoint loaded from epoch {checkpoint['epoch'] + 1}")
    print(f"Training loss: {checkpoint['loss']:.4f}")
    
    # Initialize text processor
    text_processor = TextProcessor(device=device)
    
    # Test 1: Generate random noise and see if model can denoise it
    print("\n1. Testing denoising capability...")
    with torch.no_grad():
        # Create random noisy video
        batch_size = 1
        num_frames = 8
        frame_size = 64
        
        # Start with pure noise
        x = torch.randn(batch_size, 3, num_frames, frame_size, frame_size).to(device)
        
        # Test the model at different timesteps
        for timestep in [10, 25, 40]:
            t = torch.tensor([timestep]).to(device)
            text_emb = text_processor.encode_text("A test video")
            
            # Get model prediction
            predicted_noise = model(x, t, text_emb)
            
            print(f"   Timestep {timestep}: Input range [{x.min():.3f}, {x.max():.3f}]")
            print(f"   Predicted noise range [{predicted_noise.min():.3f}, {predicted_noise.max():.3f}]")
    
    # Test 2: Generate a simple video from noise
    print("\n2. Generating sample video...")
    
    def generate_video(model, text_prompt, num_frames=8, frame_size=64, num_steps=20):
        """Simple generation function"""
        model.eval()
        with torch.no_grad():
            # Start from random noise
            x = torch.randn(1, 3, num_frames, frame_size, frame_size).to(device)
            text_emb = text_processor.encode_text(text_prompt)
            
            # Simple reverse diffusion (not full DDPM, just for testing)
            for step in range(num_steps):
                t = torch.tensor([num_steps - step - 1]).to(device)
                predicted_noise = model(x, t, text_emb)
                
                # Simple denoising step
                alpha = 0.1
                x = x - alpha * predicted_noise
            
            return x
    
    # Generate videos for different prompts
    prompts = [
        "A red circle moving in circular motion",
        "A blue rectangle bouncing around",
        "Random abstract motion"
    ]
    
    os.makedirs('test_output', exist_ok=True)
    
    for i, prompt in enumerate(prompts):
        print(f"   Generating: '{prompt}'")
        
        with torch.no_grad():
            generated_video = generate_video(model, prompt)
            video_np = VideoUtils.tensor_to_numpy(generated_video)
            
            # Save as GIF
            output_path = f'test_output/test_{i+1}.gif'
            VideoUtils.create_gif(video_np, output_path)
            print(f"   Saved: {output_path}")
    
    # Test 3: Check model outputs for different inputs
    print("\n3. Testing model consistency...")
    with torch.no_grad():
        test_inputs = [
            torch.randn(1, 3, 8, 64, 64).to(device),
            torch.randn(1, 3, 8, 64, 64).to(device) * 0.5,
            torch.zeros(1, 3, 8, 64, 64).to(device)
        ]
        
        for j, test_input in enumerate(test_inputs):
            t = torch.tensor([25]).to(device)
            text_emb = text_processor.encode_text("Test")
            
            output = model(test_input, t, text_emb)
            print(f"   Test {j+1}: Input norm {test_input.norm():.3f} -> Output norm {output.norm():.3f}")
    
    print("\n" + "=" * 50)
    print("Testing completed!")
    print(f"Check the generated videos in the 'test_output' folder")
    print("The videos will be noisy at this stage - that's normal!")
    print("As training continues, the videos will become clearer.")

if __name__ == "__main__":
    test_model()