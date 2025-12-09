import torch
import numpy as np
import cv2
from typing import List, Optional
import matplotlib.pyplot as plt
from matplotlib import animation
import torchvision.transforms as T

class VideoUtils:
    @staticmethod
    def normalize_frames(frames: torch.Tensor) -> torch.Tensor:
        """Normalize frames to [-1, 1]"""
        return frames * 2 - 1
    
    @staticmethod
    def denormalize_frames(frames: torch.Tensor) -> torch.Tensor:
        """Denormalize frames from [-1, 1] to [0, 1]"""
        return (frames + 1) / 2
    
    @staticmethod
    def resize_frames(frames: torch.Tensor, size: int) -> torch.Tensor:
        """Resize frames to target size"""
        if len(frames.shape) == 4:  # (B, C, H, W)
            return T.functional.resize(frames, size, antialias=True)
        elif len(frames.shape) == 5:  # (B, T, C, H, W)
            B, T, C, H, W = frames.shape
            frames = frames.view(B * T, C, H, W)
            frames = T.functional.resize(frames, size, antialias=True)
            return frames.view(B, T, C, size, size)
        else:
            raise ValueError(f"Unexpected frames shape: {frames.shape}")
    
    @staticmethod
    def frames_to_video(frames: np.ndarray, output_path: str, fps: int = 8):
        """Convert frames to video file"""
        # frames: (T, H, W, C) in range [0, 255]
        T, H, W, C = frames.shape
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        
        for frame in frames:
            out.write(frame.astype(np.uint8))
        
        out.release()
    
    @staticmethod
    def create_gif(frames: np.ndarray, output_path: str, fps: int = 8):
        """Create GIF from frames"""
        # frames: (T, H, W, C) in range [0, 255]
        fig = plt.figure(figsize=(8, 8))
        plt.axis('off')
        
        ims = []
        for frame in frames:
            im = plt.imshow(frame, animated=True)
            ims.append([im])
        
        ani = animation.ArtistAnimation(fig, ims, interval=1000//fps, blit=True)
        ani.save(output_path, writer='pillow', fps=fps)
        plt.close()
    
    @staticmethod
    def tensor_to_numpy(frames: torch.Tensor) -> np.ndarray:
        """Convert tensor frames to numpy array for visualization"""
        # frames: (T, C, H, W) or (B, T, C, H, W)
        if len(frames.shape) == 5:
            frames = frames[0]  # Take first batch
        
        frames = frames.detach().cpu()
        frames = VideoUtils.denormalize_frames(frames)  # [0, 1]
        frames = frames.permute(0, 2, 3, 1)  # (T, H, W, C)
        frames = (frames * 255).numpy().astype(np.uint8)
        
        return frames