"""
Quick check of training progress
"""

import torch
import os

def quick_check():
    print("Quick Training Progress Check")
    print("=" * 40)
    
    # Check available checkpoints
    checkpoint_files = [f for f in os.listdir('checkpoints') if f.startswith('checkpoint_epoch_')]
    
    if not checkpoint_files:
        print("❌ No checkpoints found!")
        return
    
    print("✅ Checkpoints found:")
    for checkpoint in sorted(checkpoint_files):
        checkpoint_path = os.path.join('checkpoints', checkpoint)
        checkpoint_data = torch.load(checkpoint_path)
        
        epoch = checkpoint_data['epoch'] + 1
        loss = checkpoint_data['loss']
        
        print(f"   {checkpoint}: Epoch {epoch}, Loss: {loss:.4f}")
    
    # Check if training is still running
    print(f"\n📊 Training progress: {len(checkpoint_files)} checkpoints saved")
    print("💡 Run 'python test_training.py' to generate sample videos")
    print("🎯 Continue training for better results!")

if __name__ == "__main__":
    quick_check()