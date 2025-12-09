import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import yaml
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from src.config.config import Config
from src.generators.video_generator import VideoGenerator
from src.data.synthetic_data import SyntheticVideoDataset  # Updated import

def setup_training(config):
    """Setup training components"""
    # Initialize generator
    generator = VideoGenerator(config)
    
    # Create synthetic dataset
    dataset = SyntheticVideoDataset(
        num_samples=config.get('training/num_samples', 5000),
        frame_size=config.get('model/frame_size', 64),
        num_frames=config.get('data/num_frames', 16)
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.get('training/batch_size', 2),
        shuffle=True,
        num_workers=2
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        generator.diffusion_model.parameters(),
        lr=config.get('training/learning_rate', 1e-4),
        weight_decay=1e-6
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config.get('training/num_epochs', 100)
    )
    
    return generator, dataloader, optimizer, scheduler

def plot_training_progress(losses, save_path="training_progress.png"):
    """Plot training loss progress"""
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Training Loss Progress')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def train():
    # Load configuration
    config = Config()
    
    # Setup training
    generator, dataloader, optimizer, scheduler = setup_training(config)
    
    # Training parameters
    num_epochs = config.get('training/num_epochs', 100)
    device = config.get('hardware/device', 'cuda')
    gradient_accumulation_steps = config.get('training/gradient_accumulation_steps', 2)
    
    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('output/training_vis', exist_ok=True)
    
    # Training statistics
    train_losses = []
    generator.diffusion_model.train()
    
    print("Starting training with synthetic data...")
    print(f"Number of samples: {len(dataloader.dataset)}")
    print(f"Batch size: {dataloader.batch_size}")
    print(f"Number of epochs: {num_epochs}")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, (videos, texts) in enumerate(progress_bar):
            # Move data to device
            videos = videos.to(device)
            
            # Training step
            loss = generator.train_step((videos, texts), optimizer)
            
            # Gradient accumulation
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            
            epoch_loss += loss
            train_losses.append(loss)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss:.4f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        # Step scheduler
        scheduler.step()
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0 or epoch == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': generator.diffusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': epoch_loss / len(dataloader),
                'config': config.config
            }
            
            torch.save(checkpoint, f'checkpoints/checkpoint_epoch_{epoch+1}.pth')
            
            # Generate sample video to monitor progress
            if epoch > 0:
                try:
                    with torch.no_grad():
                        sample_video = generator.generate(
                            text_prompt="A circle moving in circular pattern",
                            num_frames=8,
                            frame_size=64,
                            num_inference_steps=20,
                            guidance_scale=7.0,
                            seed=42
                        )
                    
                    # Save sample video
                    from src.utils.video_utils import VideoUtils
                    video_np = VideoUtils.tensor_to_numpy(sample_video.unsqueeze(0))
                    VideoUtils.create_gif(
                        video_np, 
                        f'output/training_vis/sample_epoch_{epoch+1}.gif'
                    )
                    
                    print(f"Sample GIF saved: output/training_vis/sample_epoch_{epoch+1}.gif")
                except Exception as e:
                    print(f"Could not generate sample video: {e}")
            
            print(f"Checkpoint saved at epoch {epoch+1}")
        
        # Plot training progress
        if (epoch + 1) % 20 == 0:
            plot_training_progress(train_losses, f"output/training_vis/training_loss_epoch_{epoch+1}.png")
    
    print("Training completed!")
    
    # Final checkpoint
    checkpoint = {
        'epoch': num_epochs,
        'model_state_dict': generator.diffusion_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': epoch_loss / len(dataloader),
        'config': config.config
    }
    torch.save(checkpoint, 'checkpoints/final_model.pth')
    
    # Final training plot
    plot_training_progress(train_losses, "output/training_vis/final_training_loss.png")

if __name__ == "__main__":
    train()