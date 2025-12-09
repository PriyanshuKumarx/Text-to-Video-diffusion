"""
Advanced testing with more detailed analysis
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from test_your_train import VideoDiffusionModel, Config, TextProcessor, VideoUtils

def advanced_test():
    print("Advanced Model Testing - Epoch 10")
    print("=" * 50)
    
    config = Config()
    device = config.get('hardware/device', 'cuda')
    
    # Load model
    checkpoint_path = 'checkpoints/checkpoint_epoch_30.pth'
    print(f"Loading: {checkpoint_path}")
    
    model = VideoDiffusionModel(
        in_channels=3,
        model_channels=64,
        out_channels=3,
        channel_mult=(1, 2, 4)
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    text_processor = TextProcessor(device=device)
    
    print(f"✅ Model loaded from epoch {checkpoint['epoch'] + 1}")
    print(f"📉 Final loss: {checkpoint['loss']:.4f}")
    
    # Create test directory
    os.makedirs('advanced_test', exist_ok=True)
    
    # Test 1: Generate videos with different prompts
    print("\n🎬 Generating videos with different prompts...")
    
    test_prompts = [
        "A red circle moving in circles",
        "A blue rectangle bouncing", 
        "Green triangle rotating",
        "Yellow star pulsating",
        "Random colorful patterns"
    ]
    
    def simple_generate(model, prompt, steps=30):
        """Simple generation function"""
        with torch.no_grad():
            # Start from noise
            x = torch.randn(1, 3, 8, 64, 64).to(device)
            text_emb = text_processor.encode_text(prompt)
            
            # Progressive denoising
            for step in range(steps):
                t = torch.tensor([steps - step - 1]).to(device)
                noise_pred = model(x, t, text_emb)
                x = x - 0.1 * noise_pred
            
            return x
    
    for i, prompt in enumerate(test_prompts):
        print(f"   Generating: '{prompt}'")
        
        with torch.no_grad():
            video = simple_generate(model, prompt)
            video_np = VideoUtils.tensor_to_numpy(video)
            
            # Save GIF
            gif_path = f'advanced_test/prompt_{i+1}.gif'
            VideoUtils.create_gif(video_np, gif_path)
            
            # Save first frame as image
            plt.figure(figsize=(8, 6))
            plt.imshow(video_np[0])
            plt.title(f'Prompt: {prompt}\nEpoch 10')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(f'advanced_test/prompt_{i+1}_frame0.png', dpi=100, bbox_inches='tight')
            plt.close()
            
            print(f"   ✅ Saved: {gif_path}")
    
    # Test 2: Analyze model outputs
    print("\n🔍 Analyzing model behavior...")
    
    with torch.no_grad():
        # Test with different noise levels
        noise_levels = [1.0, 0.5, 0.1]
        
        for noise_level in noise_levels:
            x = torch.randn(1, 3, 8, 64, 64).to(device) * noise_level
            t = torch.tensor([25]).to(device)
            text_emb = text_processor.encode_text("Test pattern")
            
            output = model(x, t, text_emb)
            
            print(f"   Noise level {noise_level:.1f}:")
            print(f"      Input  - Mean: {x.mean():.3f}, Std: {x.std():.3f}")
            print(f"      Output - Mean: {output.mean():.3f}, Std: {output.std():.3f}")
    
    # Test 3: Create progression video
    print("\n📈 Generating denoising progression...")
    
    def generate_progression(model, prompt, num_steps=10):
        """Show how the model denoises over time"""
        with torch.no_grad():
            x = torch.randn(1, 3, 8, 64, 64).to(device)
            text_emb = text_processor.encode_text(prompt)
            
            frames_per_step = []
            
            for step in range(num_steps):
                t = torch.tensor([num_steps - step - 1]).to(device)
                noise_pred = model(x, t, text_emb)
                x = x - 0.1 * noise_pred
                
                # Save frame at this step
                if step % 2 == 0:  # Save every 2nd step
                    frame_np = VideoUtils.tensor_to_numpy(x)
                    frames_per_step.append(frame_np[0])  # First frame of first video
            
            return frames_per_step
    
    progression_frames = generate_progression(model, "Colorful animation", 15)
    
    # Create progression GIF
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    axes = axes.flatten()
    
    for i, (frame, ax) in enumerate(zip(progression_frames[:15], axes)):
        ax.imshow(frame)
        ax.set_title(f'Step {i*2}')
        ax.axis('off')
    
    plt.suptitle('Denoising Progression - Epoch 10', fontsize=16)
    plt.tight_layout()
    plt.savefig('advanced_test/denoising_progression.png', dpi=120, bbox_inches='tight')
    plt.close()
    
    print("   ✅ Saved: advanced_test/denoising_progression.png")
    
    # Test 4: Model capacity test
    print("\n💪 Testing model capacity...")
    
    with torch.no_grad():
        # Test if model can handle different shapes
        batch_sizes = [1, 2, 4]
        
        for batch_size in batch_sizes:
            try:
                x = torch.randn(batch_size, 3, 8, 64, 64).to(device)
                t = torch.tensor([10] * batch_size).to(device)
                texts = ["Test"] * batch_size
                text_emb = text_processor.encode_text_batch(texts)
                
                output = model(x, t, text_emb)
                print(f"   Batch size {batch_size}: ✅ Works - Output shape {tuple(output.shape)}")
                
            except Exception as e:
                print(f"   Batch size {batch_size}: ❌ Failed - {e}")
    
    print("\n" + "=" * 50)
    print("🎉 Advanced testing completed!")
    print("📁 Check the 'advanced_test' folder for:")
    print("   - Generated videos for different prompts")
    print("   - First frame images")
    print("   - Denoising progression visualization")
    print("   - Model capacity analysis")
    print("\n💡 At epoch 10, expect:")
    print("   - Basic color patterns")
    print("   - Some motion hints") 
    print("   - Noise reduction capability")
    print("   - The model is learning the diffusion process!")

if __name__ == "__main__":
    advanced_test()