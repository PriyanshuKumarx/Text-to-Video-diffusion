"""
Continue training from the latest checkpoint
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
            'training': {
                'batch_size': 2,
                'learning_rate': 1e-4,
                'num_epochs': 50,
                'num_samples': 500,
            },
            'data': {
                'num_frames': 8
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

class SyntheticVideoDataset(Dataset):
    def __init__(self, num_samples: int = 500, frame_size: int = 64, num_frames: int = 8):
        self.num_samples = num_samples
        self.frame_size = frame_size
        self.num_frames = num_frames
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Simple random video for now
        video = torch.randn(3, self.num_frames, self.frame_size, self.frame_size)
        video = VideoUtils.normalize_frames(video)
        text = "A test video"
        
        return video, text

class TextProcessor:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.embedding_dim = 256
        
    def encode_text(self, text: str, max_length: int = 77) -> torch.Tensor:
        return torch.randn(1, max_length, self.embedding_dim, device=self.device)
    
    def encode_text_batch(self, texts: List[str], max_length: int = 77) -> torch.Tensor:
        embeddings = []
        for text in texts:
            embedding = self.encode_text(text, max_length)
            embeddings.append(embedding)
        return torch.cat(embeddings, dim=0)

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

class VideoGenerator:
    def __init__(self, config):
        self.config = config
        self.device = config.get('hardware/device', 'cuda')
        
        print(f"Initializing on device: {self.device}")
        
        self.diffusion_model = VideoDiffusionModel(
            in_channels=3,
            model_channels=64,
            out_channels=3,
            channel_mult=(1, 2, 4)
        ).to(self.device)
        
        self.text_processor = TextProcessor(device=self.device)
        
        self.num_timesteps = config.get('model/num_diffusion_steps', 50)
        self.betas = self._create_beta_schedule()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        print("VideoGenerator initialized successfully")
    
    def _create_beta_schedule(self, schedule_type: str = "linear"):
        if schedule_type == "linear":
            scale = 1000 / self.num_timesteps
            beta_start = scale * 1e-4
            beta_end = scale * 0.02
            return torch.linspace(beta_start, beta_end, self.num_timesteps, device=self.device)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple):
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor, text_embeddings=None, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.diffusion_model(x_noisy, t, text_embeddings)
        
        loss = F.mse_loss(predicted_noise, noise)
        return loss
    
    def train_step(self, batch, optimizer):
        videos, texts = batch
        videos = videos.to(self.device)
        
        text_embeddings = self.text_processor.encode_text_batch(texts)
        
        batch_size = videos.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device).long()
        
        loss = self.p_losses(videos, t, text_embeddings)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()

# ==================== CONTINUE TRAINING ====================

def continue_training():
    print("🔄 Continuing Training from Checkpoint")
    print("=" * 50)
    
    config = Config()
    
    # Find latest checkpoint
    checkpoint_files = [f for f in os.listdir('checkpoints') if f.startswith('checkpoint_epoch_')]
    if not checkpoint_files:
        print("❌ No checkpoints found! Start fresh training instead.")
        return
    
    latest_checkpoint = sorted(checkpoint_files)[-1]
    checkpoint_path = os.path.join('checkpoints', latest_checkpoint)
    
    print(f"📁 Loading: {latest_checkpoint}")
    
    # Initialize components
    generator = VideoGenerator(config)
    dataset = SyntheticVideoDataset(
        num_samples=config.get('training/num_samples', 500),
        frame_size=config.get('model/frame_size', 64),
        num_frames=config.get('data/num_frames', 8)
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.get('training/batch_size', 2),
        shuffle=True
    )
    
    optimizer = torch.optim.AdamW(
        generator.diffusion_model.parameters(),
        lr=config.get('training/learning_rate', 1e-4)
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    generator.diffusion_model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    
    num_epochs = config.get('training/num_epochs', 50)
    remaining_epochs = num_epochs - start_epoch
    
    print(f"✅ Loaded checkpoint from epoch {start_epoch}")
    print(f"📊 Previous loss: {checkpoint['loss']:.4f}")
    print(f"🎯 Training for {remaining_epochs} more epochs (up to {num_epochs} total)")
    print()
    
    generator.diffusion_model.train()
    
    for epoch in range(start_epoch, num_epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (videos, texts) in enumerate(progress_bar):
            loss = generator.train_step((videos, texts), optimizer)
            epoch_loss += loss
            
            progress_bar.set_postfix({
                'loss': f'{loss:.4f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}'
            })
        
        avg_loss = epoch_loss / len(dataloader)
        print(f'Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}')
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': generator.diffusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss
            }
            torch.save(checkpoint, f'checkpoints/checkpoint_epoch_{epoch+1}.pth')
            print(f"💾 Checkpoint saved: checkpoints/checkpoint_epoch_{epoch+1}.pth")
    
    # Save final model
    torch.save(generator.diffusion_model.state_dict(), 'checkpoints/final_model.pth')
    print("🎉 Training completed! Final model saved.")

if __name__ == "__main__":
    continue_training()