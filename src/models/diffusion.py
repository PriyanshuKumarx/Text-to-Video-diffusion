import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for timesteps"""
    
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
    """Time embedding network"""
    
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
    """3D Residual block with time conditioning"""
    
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Normalization layers with correct group numbers
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        
        # Convolutions
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        
        # Time embedding projection
        self.time_emb_proj = nn.Linear(time_emb_dim, out_channels)
        
        # Residual connection
        if in_channels != out_channels:
            self.residual_conv = nn.Conv3d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        device = x.device
        t_emb = t_emb.to(device)
        
        # First conv + norm + activation
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add time embedding
        t_emb = self.time_emb_proj(t_emb)
        # Add extra dimensions for broadcasting: (B, C) -> (B, C, 1, 1, 1)
        h = h + t_emb.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # Second conv + norm + activation
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        return h + self.residual_conv(x)

class Downsample3D(nn.Module):
    """3D Downsampling layer"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, 3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class Upsample3D(nn.Module):
    """3D Upsampling layer"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)

class VideoDiffusionModel(nn.Module):
    """Simplified U-Net for video diffusion with proper channel management"""
    
    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 64,
        out_channels: int = 3,
        channel_mult: Tuple[int] = (1, 2, 4, 8),
        time_embed_dim: int = 256,
        text_embed_dim: int = 512,   # 🔹 NEW: text embedding dim
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.time_embed_dim = time_embed_dim
        self.text_embed_dim = text_embed_dim
        
        # Time embedding
        self.time_embed = TimeEmbedding(model_channels, time_embed_dim)
        
        # 🔹 NEW: projection from text embedding -> time embedding dim
        self.text_proj = nn.Linear(text_embed_dim, time_embed_dim)
        
        # Initial convolution
        self.input_conv = nn.Conv3d(in_channels, model_channels, 3, padding=1)
        
        # Downsample blocks
        self.down_blocks = nn.ModuleList()
        ch = model_channels
        ds = 1
        
        # First block (no downsampling)
        self.down_blocks.append(ResBlock3D(ch, ch, time_embed_dim))
        
        # Subsequent blocks with downsampling
        for i, mult in enumerate(channel_mult):
            out_ch = model_channels * mult
            self.down_blocks.append(ResBlock3D(ch, out_ch, time_embed_dim))
            ch = out_ch
            if i < len(channel_mult) - 1:  # Don't downsample after last block
                self.down_blocks.append(Downsample3D(ch))
                ds *= 2
        
        # Middle block
        self.middle_block = ResBlock3D(ch, ch, time_embed_dim)
        
        # Upsample blocks
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = model_channels * mult
            
            # Upsample first (except for the first up block)
            if i > 0:
                self.up_blocks.append(Upsample3D(ch))
            
            self.up_blocks.append(ResBlock3D(ch, out_ch, time_embed_dim))
            ch = out_ch
        
        # Final block (no upsampling)
        self.up_blocks.append(ResBlock3D(ch, model_channels, time_embed_dim))
        ch = model_channels
        
        # Final layers
        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = nn.Conv3d(ch, out_channels, 3, padding=1)
        
    def forward(
        self, 
        x: torch.Tensor, 
        t: torch.Tensor, 
        text_embeddings: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass"""
        # x: (B, C, T, H, W)
        device = x.device
        t = t.to(device)
        if text_embeddings is not None:
            text_embeddings = text_embeddings.to(device)
        
        # Time embedding (B, time_embed_dim)
        t_emb = self.time_embed(t)
        
        # 🔹 Add text conditioning to time embedding if provided
        if text_embeddings is not None:
            # handle both (B, seq_len, D) and (B, D)
            if text_embeddings.dim() == 3:
                text_emb = text_embeddings.mean(dim=1)  # (B, D)
            else:
                text_emb = text_embeddings  # (B, D)
            
            # Project to time_embed_dim
            text_emb = self.text_proj(text_emb)        # (B, time_embed_dim)
            t_emb = t_emb + text_emb                   # ✅ shapes match
        
        # Initial convolution
        h = self.input_conv(x)
        
        # Downsample path
        hs = [h]
        for block in self.down_blocks:
            if isinstance(block, ResBlock3D):
                h = block(h, t_emb)
                hs.append(h)
            else:
                h = block(h)
                hs.append(h)
        
        # Middle
        h = self.middle_block(h, t_emb)
        
        # Upsample path
        for block in self.up_blocks:
            if isinstance(block, ResBlock3D):
                h = block(h, t_emb)
            else:
                h = block(h)
        
        # Final output
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)
        
        return h
