import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional
import math
from torch.utils.data import Dataset
from ..utils.video_utils import VideoUtils

class SyntheticVideoGenerator:
    """Generate synthetic videos for training without external data"""
    
    def __init__(self, frame_size: int = 64, num_frames: int = 16):
        self.frame_size = frame_size
        self.num_frames = num_frames
        
    def generate_moving_shape(self, shape_type: str = "circle") -> torch.Tensor:
        """Generate video with moving shapes"""
        frames = []
        
        for t in range(self.num_frames):
            frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.float32)
            
            # Time-based animation
            progress = t / self.num_frames
            center_x = int(self.frame_size * 0.5 + self.frame_size * 0.3 * math.sin(2 * math.pi * progress))
            center_y = int(self.frame_size * 0.5 + self.frame_size * 0.3 * math.cos(2 * math.pi * progress))
            size = int(self.frame_size * 0.1 * (1 + 0.5 * math.sin(4 * math.pi * progress)))
            
            color = (
                0.7 + 0.3 * math.sin(2 * math.pi * progress),
                0.7 + 0.3 * math.sin(2 * math.pi * progress + 2),
                0.7 + 0.3 * math.sin(2 * math.pi * progress + 4)
            )
            
            if shape_type == "circle":
                cv2.circle(frame, (center_x, center_y), size, color, -1)
            elif shape_type == "rectangle":
                pt1 = (center_x - size, center_y - size)
                pt2 = (center_x + size, center_y + size)
                cv2.rectangle(frame, pt1, pt2, color, -1)
            elif shape_type == "triangle":
                pts = np.array([
                    [center_x, center_y - size],
                    [center_x - size, center_y + size],
                    [center_x + size, center_y + size]
                ], np.int32)
                cv2.fillPoly(frame, [pts], color)
            
            frames.append(frame)
        
        # Convert to tensor (T, C, H, W)
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        return VideoUtils.normalize_frames(video)
    
    def generate_color_transition(self) -> torch.Tensor:
        """Generate video with color transitions"""
        frames = []
        
        for t in range(self.num_frames):
            progress = t / self.num_frames
            frame = np.ones((self.frame_size, self.frame_size, 3), dtype=np.float32)
            
            # Smooth color transition
            r = 0.5 + 0.5 * math.sin(2 * math.pi * progress)
            g = 0.5 + 0.5 * math.sin(2 * math.pi * progress + 2)
            b = 0.5 + 0.5 * math.sin(2 * math.pi * progress + 4)
            
            frame[:, :, 0] *= r
            frame[:, :, 1] *= g
            frame[:, :, 2] *= b
            
            frames.append(frame)
        
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        return VideoUtils.normalize_frames(video)
    
    def generate_zooming_pattern(self) -> torch.Tensor:
        """Generate zooming in/out pattern"""
        frames = []
        
        for t in range(self.num_frames):
            frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.float32)
            progress = t / self.num_frames
            
            # Zoom factor oscillates
            zoom = 0.2 + 0.6 * (1 + math.sin(2 * math.pi * progress)) / 2
            
            # Create concentric circles
            center = (self.frame_size // 2, self.frame_size // 2)
            max_radius = self.frame_size // 2
            
            for i in range(5):
                radius = int(max_radius * zoom * (i + 1) / 5)
                color = (i * 0.2, (i * 0.3) % 1.0, (i * 0.4) % 1.0)
                cv2.circle(frame, center, radius, color, 2)
            
            frames.append(frame)
        
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        return VideoUtils.normalize_frames(video)
    
    def generate_wave_pattern(self) -> torch.Tensor:
        """Generate wave-like pattern animation"""
        frames = []
        
        for t in range(self.num_frames):
            frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.float32)
            progress = t / self.num_frames
            
            for i in range(self.frame_size):
                for j in range(self.frame_size):
                    # Wave equation
                    wave1 = math.sin(2 * math.pi * (i / 20 + progress))
                    wave2 = math.sin(2 * math.pi * (j / 20 + progress * 1.5))
                    wave3 = math.sin(2 * math.pi * ((i + j) / 30 + progress * 0.7))
                    
                    r = 0.5 + 0.5 * wave1
                    g = 0.5 + 0.5 * wave2
                    b = 0.5 + 0.5 * wave3
                    
                    frame[i, j] = [r, g, b]
            
            frames.append(frame)
        
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        return VideoUtils.normalize_frames(video)
    
    def generate_particle_system(self) -> torch.Tensor:
        """Generate simple particle system"""
        frames = []
        num_particles = 20
        
        # Initialize random particles
        particles = []
        for _ in range(num_particles):
            particle = {
                'pos': np.random.rand(2) * self.frame_size,
                'vel': (np.random.rand(2) - 0.5) * 4,
                'color': np.random.rand(3),
                'size': np.random.randint(3, 8)
            }
            particles.append(particle)
        
        for t in range(self.num_frames):
            frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.float32)
            
            for particle in particles:
                x, y = particle['pos'].astype(int)
                size = particle['size']
                color = particle['color']
                
                if 0 <= x < self.frame_size and 0 <= y < self.frame_size:
                    cv2.circle(frame, (x, y), size, color.tolist(), -1)
                
                # Update position
                particle['pos'] += particle['vel']
                
                # Bounce off walls
                if particle['pos'][0] <= 0 or particle['pos'][0] >= self.frame_size - 1:
                    particle['vel'][0] *= -1
                if particle['pos'][1] <= 0 or particle['pos'][1] >= self.frame_size - 1:
                    particle['vel'][1] *= -1
                
                # Keep within bounds
                particle['pos'] = np.clip(particle['pos'], 0, self.frame_size - 1)
            
            frames.append(frame)
        
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        return VideoUtils.normalize_frames(video)

class SyntheticVideoDataset(Dataset):
    """Dataset that generates synthetic videos on-the-fly"""
    
    def __init__(self, num_samples: int = 1000, frame_size: int = 64, num_frames: int = 16):
        self.num_samples = num_samples
        self.frame_size = frame_size
        self.num_frames = num_frames
        self.generator = SyntheticVideoGenerator(frame_size, num_frames)
        
        # Define video types and their descriptions
        self.video_types = [
            ("moving_circle", "A circle moving in circular pattern"),
            ("moving_rectangle", "A rectangle bouncing around"),
            ("moving_triangle", "A triangle rotating and moving"),
            ("color_transition", "Smooth color transitions"),
            ("zooming_pattern", "Zooming concentric circles"),
            ("wave_pattern", "Animated wave patterns"),
            ("particle_system", "Particles bouncing around")
        ]
        
        # Text prompts for each video type
        self.text_prompts = {
            "moving_circle": [
                "A red circle moving in circles",
                "A ball rotating in circular motion",
                "Circular movement of a sphere",
                "A dot orbiting around center"
            ],
            "moving_rectangle": [
                "A rectangle bouncing around",
                "A square moving randomly",
                "A block bouncing off walls",
                "Rectangular shape in motion"
            ],
            "moving_triangle": [
                "A triangle rotating",
                "Triangular shape moving around",
                "A pyramid shape in motion",
                "Rotating triangle animation"
            ],
            "color_transition": [
                "Smooth color transitions",
                "Rainbow color changes",
                "Gradual color shifting",
                "Color spectrum animation"
            ],
            "zooming_pattern": [
                "Zooming concentric circles",
                "Expanding and contracting rings",
                "Pulsating circular patterns",
                "Animated target pattern"
            ],
            "wave_pattern": [
                "Animated wave patterns",
                "Rippling water effect",
                "Undulating wave animation",
                "Sine wave visualization"
            ],
            "particle_system": [
                "Particles bouncing around",
                "Bouncing balls animation",
                "Multiple dots in motion",
                "Particle system simulation"
            ]
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Randomly select video type
        video_type, description = self.video_types[idx % len(self.video_types)]
        
        # Generate video based on type
        if video_type == "moving_circle":
            video = self.generator.generate_moving_shape("circle")
        elif video_type == "moving_rectangle":
            video = self.generator.generate_moving_shape("rectangle")
        elif video_type == "moving_triangle":
            video = self.generator.generate_moving_shape("triangle")
        elif video_type == "color_transition":
            video = self.generator.generate_color_transition()
        elif video_type == "zooming_pattern":
            video = self.generator.generate_zooming_pattern()
        elif video_type == "wave_pattern":
            video = self.generator.generate_wave_pattern()
        elif video_type == "particle_system":
            video = self.generator.generate_particle_system()
        else:
            video = self.generator.generate_moving_shape("circle")
        
        # Select random text prompt for this video type
        prompts = self.text_prompts[video_type]
        text = prompts[idx % len(prompts)]
        
        return video, text
    
    def visualize_sample(self, idx: int = 0, save_path: Optional[str] = None):
        """Visualize a sample from the dataset"""
        import matplotlib.pyplot as plt
        
        video, text = self[idx]
        video_np = VideoUtils.tensor_to_numpy(video.unsqueeze(0))
        
        # Plot first 8 frames
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()
        
        for i, ax in enumerate(axes):
            if i < len(video_np):
                ax.imshow(video_np[i])
                ax.set_title(f'Frame {i+1}')
                ax.axis('off')
        
        plt.suptitle(f'Text: {text}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()
        
        plt.close()

# Quick test function
def test_synthetic_data():
    """Test the synthetic data generation"""
    dataset = SyntheticVideoDataset(num_samples=10, frame_size=64, num_frames=8)
    
    print("Testing synthetic data generation...")
    for i in range(3):
        video, text = dataset[i]
        print(f"Sample {i+1}:")
        print(f"  Video shape: {video.shape}")
        print(f"  Text: {text}")
        print(f"  Video range: [{video.min():.3f}, {video.max():.3f}]")
        print()
    
    # Visualize one sample
    dataset.visualize_sample(0, "sample_visualization.png")
    print("Sample visualization saved as 'sample_visualization.png'")

if __name__ == "__main__":
    test_synthetic_data()