from model_utility import get_gpu_count
from copy import deepcopy
import os


SDXL_CONFIG = {
    "default": {
        "lr": 1.2e-5,
        "network_dim": 64,
        "network_alpha": 32,
        "train_batch_size": 6,
        "max_train_steps": 2000,
        "save_every_n_epochs": 20,
        "mixed_precision": "bf16",
        "gradient_checkpointing": True,
        "optimizer": "AdamW8Bit",
        "scheduler": "constant_with_warmup",
        "warmup_steps": 100
    }
}

FLUX_CONFIG = {
    "default": {
        "lr": 1e-5,
        "text_encoder_lr": 8e-6,
        "network_dim": 256,
        "network_alpha": 128,
        "train_batch_size": 2,
        "max_train_steps": 4000,
        "save_every_n_epochs": 30,
        "mixed_precision": "bf16",
        "gradient_checkpointing": True,
        "optimizer": "Adafactor",
        "scheduler": "cosine",
        "warmup_steps": 200,
        "train_double_block": True,
        "train_single_block": True,
        "train_t5xxl": True
    }
}


def get_sdxl_training_config(task_id: str, model_name: str, dataset_size: int) -> dict:
    config = deepcopy(SDXL_CONFIG["default"])
    
    # Adaptive settings based on dataset size
    if dataset_size < 20:
        config["max_train_steps"] = 1500
        config["network_dim"] = 48
        config["lr"] = 1.5e-5
    elif dataset_size > 40:
        config["max_train_steps"] = 2500
        config["network_dim"] = 96
        config["lr"] = 1e-5
    
    # Model-specific optimizations
    if "anime" in model_name.lower() or "cartoon" in model_name.lower():
        config["network_dim"] = 128
        config["network_alpha"] = 64
    elif "realistic" in model_name.lower() or "photo" in model_name.lower():
        config["lr"] = 8e-6
        config["train_batch_size"] = 4
    
    return config


def get_flux_training_config(task_id: str, model_name: str, dataset_size: int) -> dict:
    config = deepcopy(FLUX_CONFIG["default"])
    
    # Adaptive settings based on dataset size
    if dataset_size < 20:
        config["max_train_steps"] = 3000
        config["network_dim"] = 192
        config["lr"] = 1.2e-5
    elif dataset_size > 40:
        config["max_train_steps"] = 5000
        config["network_dim"] = 384
        config["lr"] = 8e-6
    
    # Advanced FLUX optimizations
    config["t5xxl_max_token_length"] = 512
    config["timestep_sampling"] = "sigmoid"
    config["discrete_flow_shift"] = 3.1582
    config["model_prediction_type"] = "raw"
    config["guidance_scale"] = 1.0
    
    return config


def generate_sdxl_toml_config(base_config: dict, custom_config: dict) -> str:
    """Generate optimized SDXL TOML configuration"""
    toml_content = f"""# Optimized SDXL Training Configuration
# Auto-generated for maximum performance

# Model Configuration
pretrained_model_name_or_path = "{base_config.get('pretrained_model_name_or_path', 'stabilityai/stable-diffusion-xl-base-1.0')}"
clip_skip = 1
xformers = true
no_half_vae = true

# Network Configuration
network_module = "networks.lora"
network_dim = {custom_config['network_dim']}
network_alpha = {custom_config['network_alpha']}
network_args = []

# Training Configuration
train_data_dir = "{base_config['train_data_dir']}"
resolution = "1024,1024"
train_batch_size = {custom_config['train_batch_size']}
max_train_steps = {custom_config['max_train_steps']}
learning_rate = {custom_config['lr']}
unet_lr = {custom_config['lr']}
text_encoder_lr = {custom_config.get('text_encoder_lr', custom_config['lr'] * 0.8)}
lr_scheduler = "{custom_config['scheduler']}"
lr_scheduler_num_cycles = 1
lr_scheduler_power = 1
lr_warmup_steps = {custom_config['warmup_steps']}

# Optimization
optimizer_type = "{custom_config['optimizer']}"
optimizer_args = ["scale_parameter=False", "relative_step=False", "warmup_init=False", "weight_decay=0.01"]
max_grad_norm = 1
gradient_checkpointing = {str(custom_config['gradient_checkpointing']).lower()}
gradient_accumulation_steps = 1
mixed_precision = "{custom_config['mixed_precision']}"

# Advanced Settings
enable_bucket = true
bucket_reso_steps = 64
bucket_no_upscale = true
min_bucket_reso = 256
max_bucket_reso = 2048
caption_extension = ".txt"
cache_latents = true
cache_latents_to_disk = true
max_data_loader_n_workers = 0

# Loss Configuration
loss_type = "l2"
huber_schedule = "snr"
huber_c = 0.1
min_snr_gamma = 5
scale_weight_norms = 5
prior_loss_weight = 1

# Noise Settings
noise_offset_type = "Original"
noise_offset = 0.0357
adaptive_noise_scale = 0.00357
multires_noise_iterations = 6
multires_noise_discount = 0.3

# Saving
save_precision = "bf16"
save_model_as = "safetensors"
save_every_n_epochs = {custom_config['save_every_n_epochs']}
save_state = false
output_dir = "{base_config.get('output_dir', '/app/outputs')}"
output_name = "last"
huggingface_repo_id = "{base_config.get('huggingface_repo_id', '')}"
huggingface_token = "{base_config.get('huggingface_token', '')}"
huggingface_repo_type = "model"
huggingface_repo_visibility = "public"
huggingface_path_in_repo = "checkpoint"
async_upload = true

# Sampling
sample_prompts = ""
sample_sampler = "euler_a"

# Logging
log_prefix = "sdxl_lora"
log_tracker_name = "tensorboard"
log_tracker_config = {{"project_name": "sdxl_lora_training"}}
wandb_run_name = "last"

# Memory Optimization
mem_eff_save = true
vae_batch_size = 4

# Other
seed = 42
max_token_length = 75
training_comment = "Optimized SDXL LoRA training"
"""
    return toml_content


def generate_flux_toml_config(base_config: dict, custom_config: dict) -> str:
    """Generate optimized FLUX TOML configuration"""
    toml_content = f"""# Optimized FLUX Training Configuration
# Auto-generated for maximum performance

# Model Paths
pretrained_model_name_or_path = "{base_config.get('pretrained_model_name_or_path', '/app/flux/unet.safetensors')}"
clip_l = "/app/flux/clip_l.safetensors"
t5xxl = "/app/flux/t5xxl_fp16.safetensors"
ae = "/app/flux/ae.safetensors"
apply_t5_attn_mask = true

# Network Configuration
network_module = "networks.lora_flux"
network_dim = {custom_config['network_dim']}
network_alpha = {custom_config['network_alpha']}
network_args = [
    "train_double_block_indices=all",
    "train_single_block_indices=all", 
    "train_t5xxl=True",
]

# Training Configuration
train_data_dir = "{base_config['train_data_dir']}"
resolution = "1024,1024"
train_batch_size = {custom_config['train_batch_size']}
max_train_steps = {custom_config['max_train_steps']}
learning_rate = {custom_config['lr']}
unet_lr = {custom_config['lr']}
text_encoder_lr = [{custom_config.get('text_encoder_lr', custom_config['lr'] * 0.8)}, {custom_config.get('text_encoder_lr', custom_config['lr'] * 0.8)}]
lr_scheduler = "{custom_config['scheduler']}"
lr_scheduler_args = []
lr_scheduler_num_cycles = 1
lr_scheduler_power = 1

# FLUX-specific Settings
t5xxl_max_token_length = 512
discrete_flow_shift = 3.1582
model_prediction_type = "raw"
timestep_sampling = "sigmoid"
guidance_scale = 1.0
max_timestep = 1000
highvram = true
full_bf16 = true

# Optimization
optimizer_type = "{custom_config['optimizer']}"
optimizer_args = [
    "scale_parameter=False",
    "relative_step=False",
    "warmup_init=False",
    "weight_decay=0.01",
]
gradient_checkpointing = {str(custom_config['gradient_checkpointing']).lower()}
gradient_accumulation_steps = 1
mixed_precision = "{custom_config['mixed_precision']}"

# Advanced Settings
enable_bucket = true
bucket_reso_steps = 64
bucket_no_upscale = true
min_bucket_reso = 256
max_bucket_reso = 2048
caption_extension = ".txt"
cache_latents = true
cache_latents_to_disk = true
max_data_loader_n_workers = 0

# Loss Configuration
loss_type = "l2"
huber_scale = 1
huber_c = 0.1
huber_schedule = "snr"

# Saving
save_precision = "float"
save_model_as = "safetensors"
save_every_n_epochs = {custom_config['save_every_n_epochs']}
mem_eff_save = true
output_dir = "{base_config.get('output_dir', '/app/outputs')}"
output_name = "last"
huggingface_repo_id = "{base_config.get('huggingface_repo_id', '')}"
huggingface_token = "{base_config.get('huggingface_token', '')}"
huggingface_repo_type = "model"
huggingface_repo_visibility = "public"
huggingface_path_in_repo = "checkpoint"

# Sampling
sample_prompts = ""
sample_sampler = "euler_a"

# Memory Optimization
vae_batch_size = 4
dynamo_backend = "no"

# Other
seed = 1
epoch = 100
wandb_run_name = "last"
xformers = true
"""
    return toml_content


def create_image_training_files(task_id: str, model_type: str, model_name: str, dataset_size: int, output_dir: str):
    """Create all necessary files for image training"""
    os.makedirs(output_dir, exist_ok=True)
    
    if model_type.lower() == "sdxl":
        custom_config = get_sdxl_training_config(task_id, model_name, dataset_size)
        base_config = {
            "train_data_dir": f"/dataset/images/{task_id}/img/",
            "output_dir": "/app/outputs",
            "pretrained_model_name_or_path": model_name
        }
        config_content = generate_sdxl_toml_config(base_config, custom_config)
        config_filename = f"sdxl_config_{task_id}.toml"
    else:  # FLUX
        custom_config = get_flux_training_config(task_id, model_name, dataset_size)
        base_config = {
            "train_data_dir": f"/dataset/images/{task_id}/img/",
            "output_dir": "/app/outputs",
            "pretrained_model_name_or_path": f"/app/flux/flux_unet_{model_name.replace('/', '_')}.safetensors"
        }
        config_content = generate_flux_toml_config(base_config, custom_config)
        config_filename = f"flux_config_{task_id}.toml"
    
    config_path = os.path.join(output_dir, config_filename)
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"Created optimized {model_type} configuration at: {config_path}")
    return config_path