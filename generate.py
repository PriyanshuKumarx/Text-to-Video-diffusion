import torch
import argparse
import os
from src.config.config import Config
from src.generators.video_generator import VideoGenerator
from src.utils.video_utils import VideoUtils

def main():
    parser = argparse.ArgumentParser(description='Generate video from text prompt')
    parser.add_argument('--prompt', type=str, required=True, help='Text prompt for video generation')
    parser.add_argument('--output', type=str, default='output/video.mp4', help='Output video path')
    parser.add_argument('--num_frames', type=int, default=16, help='Number of frames in video')
    parser.add_argument('--frame_size', type=int, default=256, help='Frame size')
    parser.add_argument('--num_steps', type=int, default=50, help='Number of diffusion steps')
    parser.add_argument('--guidance_scale', type=float, default=7.5, help='Classifier-free guidance scale')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    
    # Initialize generator
    generator = VideoGenerator(config)
    
    # Load pretrained weights if available
    checkpoint_path = 'checkpoints/checkpoint_epoch_100.pth'
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        generator.diffusion_model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded pretrained weights")
    else:
        print("No pretrained weights found. Using random initialization.")
    
    # Generate video
    print(f"Generating video for prompt: '{args.prompt}'")
    
    with torch.no_grad():
        video = generator.generate(
            text_prompt=args.prompt,
            num_frames=args.num_frames,
            frame_size=args.frame_size,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed
        )
    
    # Convert to numpy for saving
    video_np = VideoUtils.tensor_to_numpy(video.unsqueeze(0))
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Save video
    if args.output.endswith('.gif'):
        VideoUtils.create_gif(video_np, args.output)
    else:
        VideoUtils.frames_to_video(video_np, args.output)
    
    print(f"Video saved to: {args.output}")

if __name__ == "__main__":
    main()