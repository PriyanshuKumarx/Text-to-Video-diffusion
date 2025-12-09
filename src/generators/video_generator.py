import torch
import torch.nn.functional as F
from typing import Optional, List, Union
import numpy as np
from tqdm import tqdm
import sys
import os

# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.diffusion import VideoDiffusionModel
from utils.text_processor import TextProcessor
from utils.video_utils import VideoUtils

class VideoGenerator:
    """Text-to-Video Generator using Diffusion Models"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.get('hardware/device', 'cuda')
        
        print(f"Initializing models on device: {self.device}")
        
        # Initialize models
        self.diffusion_model = VideoDiffusionModel(
            in_channels=3,
            model_channels=64,
            out_channels=3,
            channel_mult=(1, 2, 4)
        ).to(self.device)
        
        self.text_processor = TextProcessor(device=self.device)
        
        # Diffusion parameters - create on the same device
        self.num_timesteps = config.get('model/num_diffusion_steps', 50)
        self.betas = self._create_beta_schedule()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
        
        # For posterior variance in diffusion
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
        print("VideoGenerator initialized successfully on CUDA")
    
    def _create_beta_schedule(self, schedule_type: str = "linear"):
        """Create beta schedule for diffusion process"""
        if schedule_type == "linear":
            scale = 1000 / self.num_timesteps
            beta_start = scale * 1e-4
            beta_end = scale * 0.02
            return torch.linspace(beta_start, beta_end, self.num_timesteps, device=self.device)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
    
    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple):
        """Extract appropriate timestep values"""
        batch_size = t.shape[0]
        out = a.gather(-1, t)  # Keep on same device
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
        """Forward diffusion process: q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(
        self, 
        x_start: torch.Tensor, 
        t: torch.Tensor, 
        text_embeddings: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None
    ):
        """Calculate training loss for diffusion model"""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.diffusion_model(x_noisy, t, text_embeddings)
        
        # Simple MSE loss between predicted and actual noise
        loss = F.mse_loss(predicted_noise, noise)
        return loss
    
    @torch.no_grad()
    def p_sample(
        self, 
        x: torch.Tensor, 
        t: torch.Tensor, 
        t_index: int,
        text_embeddings: Optional[torch.Tensor] = None,
        guidance_scale: float = 7.5
    ):
        """Reverse diffusion process single step"""
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas_cumprod, t, x.shape)
        
        # Model prediction
        model_output = self.diffusion_model(x, t, text_embeddings)
        
        # Classifier-free guidance
        if guidance_scale > 1.0 and text_embeddings is not None:
            # Unconditional prediction
            uncond_embeddings = self.text_processor.get_empty_embedding(x.shape[0])
            uncond_output = self.diffusion_model(x, t, uncond_embeddings)
            
            # Combine conditional and unconditional
            model_output = uncond_output + guidance_scale * (model_output - uncond_output)
        
        # Calculate x_{t-1}
        pred_xstart = sqrt_recip_alphas_t * (
            x - betas_t * model_output / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t_index == 0:
            return pred_xstart
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return pred_xstart + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(
        self, 
        shape: tuple,
        text_embeddings: Optional[torch.Tensor] = None,
        guidance_scale: float = 7.5
    ):
        """Full reverse diffusion process"""
        batch_size = shape[0]
        img = torch.randn(shape, device=self.device)
        
        imgs = []
        
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='Sampling'):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            img = self.p_sample(img, t, i, text_embeddings, guidance_scale)
            imgs.append(img.cpu())
        
        return img, imgs
    
    @torch.no_grad()
    def generate(
        self, 
        text_prompt: str,
        num_frames: int = 8,
        frame_size: int = 64,
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """Generate video from text prompt"""
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        # Encode text
        text_embeddings = self.text_processor.encode_text(text_prompt)
        
        # Generate video
        shape = (1, 3, num_frames, frame_size, frame_size)
        
        print(f"Generating video on CUDA: {num_frames} frames, {frame_size}x{frame_size}")
        
        with torch.no_grad():
            video, _ = self.p_sample_loop(
                shape, 
                text_embeddings, 
                guidance_scale
            )
        
        return video[0]  # Remove batch dimension
    
    def train_step(self, batch, optimizer):
        """Single training step"""
        videos, texts = batch
        videos = videos.to(self.device)
        
        # Encode texts
        text_embeddings = self.text_processor.encode_text_batch(texts)
        
        # Sample random timesteps
        batch_size = videos.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device).long()
        
        # Calculate loss
        loss = self.p_losses(videos, t, text_embeddings)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()