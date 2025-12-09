"""
Demo script to test the synthetic data generation and basic functionality
"""

import torch
from src.data.synthetic_data import SyntheticVideoDataset, test_synthetic_data
from src.config.config import Config
from src.generators.video_generator import VideoGenerator

def demo_synthetic_data():
    """Demonstrate synthetic data generation"""
    print("=== Synthetic Data Demo ===")
    test_synthetic_data()
    
    # Create a small dataset and visualize samples
    dataset = SyntheticVideoDataset(num_samples=5, frame_size=64, num_frames=8)
    
    for i in range(3):
        dataset.visualize_sample(i, f"demo_sample_{i+1}.png")
        print(f"Demo sample {i+1} saved as 'demo_sample_{i+1}.png'")

def demo_model_initialization():
    """Test model initialization"""
    print("\n=== Model Initialization Demo ===")
    
    config = Config()
    generator = VideoGenerator(config)
    
    # Test with a small input
    batch_size = 2
    test_video = torch.randn(batch_size, 3, 8, 32, 32)
    test_timestep = torch.tensor([10, 20])
    test_text = ["A test prompt", "Another test prompt"]
    
    # Encode text
    text_embeddings = generator.text_processor.encode_text_batch(test_text)
    
    # Forward pass
    with torch.no_grad():
        output = generator.diffusion_model(test_video, test_timestep, text_embeddings)
    
    print(f"Input shape: {test_video.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model test passed! Output range: [{output.min():.3f}, {output.max():.3f}]")

def demo_training_step():
    """Test a single training step"""
    print("\n=== Training Step Demo ===")
    
    config = Config()
    generator = VideoGenerator(config)
    
    # Create synthetic batch
    dataset = SyntheticVideoDataset(num_samples=10, frame_size=64, num_frames=8)
    video, text = dataset[0]
    
    # Add batch dimension
    videos = video.unsqueeze(0)
    texts = [text]
    
    # Test training step
    optimizer = torch.optim.AdamW(generator.diffusion_model.parameters(), lr=1e-4)
    loss = generator.train_step((videos, texts), optimizer)
    
    print(f"Training step completed! Loss: {loss:.4f}")

def quick_train_demo():
    """Quick training demo with very few steps"""
    print("\n=== Quick Training Demo ===")
    
    config = Config()
    config.config.training.num_epochs = 5  # Just 5 epochs for demo
    config.config.training.num_samples = 100  # Small dataset
    
    generator = VideoGenerator(config)
    
    from src.data.synthetic_data import SyntheticVideoDataset
    from torch.utils.data import DataLoader
    
    dataset = SyntheticVideoDataset(num_samples=100, frame_size=64, num_frames=8)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    optimizer = torch.optim.AdamW(generator.diffusion_model.parameters(), lr=1e-4)
    
    generator.diffusion_model.train()
    
    for epoch in range(3):  # Just 3 epochs for demo
        total_loss = 0
        for batch_idx, (videos, texts) in enumerate(dataloader):
            if batch_idx >= 5:  # Only 5 batches per epoch
                break
                
            loss = generator.train_step((videos, texts), optimizer)
            total_loss += loss
            
            print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss:.4f}")
        
        avg_loss = total_loss / min(5, len(dataloader))
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
    
    print("Quick training demo completed!")

if __name__ == "__main__":
    # Run all demos
    demo_synthetic_data()
    demo_model_initialization()
    demo_training_step()
    quick_train_demo()
    
    print("\n=== All demos completed successfully! ===")
    print("\nNext steps:")
    print("1. Run 'python train.py' to start full training")
    print("2. Run 'python generate.py --prompt \"Your prompt\"' to generate videos")
    print("3. Check the generated samples in 'output/training_vis/' during training")