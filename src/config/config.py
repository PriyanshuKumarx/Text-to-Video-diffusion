import os
from omegaconf import DictConfig, OmegaConf
import yaml

class Config:
    def __init__(self, config_path="config.yaml"):
        self.config = self.load_config(config_path)
        
    def load_config(self, config_path):
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return OmegaConf.create(yaml.safe_load(f))
        else:
            return self.get_default_config()
    
    def get_default_config(self):
        return OmegaConf.create({
            'model': {
                'model_name': 'runwayml/stable-diffusion-v1-5',
                'video_length': 16,
                'frame_size': 256,
                'num_diffusion_steps': 50,
                'guidance_scale': 7.5
            },
            'training': {
                'batch_size': 2,
                'learning_rate': 1e-4,
                'num_epochs': 100,
                'gradient_accumulation_steps': 2,
                'mixed_precision': 'fp16'
            },
            'data': {
                'dataset_path': './data',
                'max_text_length': 77,
                'num_frames': 16
            },
            'generation': {
                'num_inference_steps': 50,
                'seed': 42
            },
            'hardware': {
                'device': 'cuda',
                'enable_xformers': True
            }
        })
    
    def get(self, key, default=None):
        return OmegaConf.select(self.config, key, default=default)
    
    def save(self, path):
        with open(path, 'w') as f:
            yaml.dump(OmegaConf.to_object(self.config), f)