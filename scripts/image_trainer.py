#!/usr/bin/env python3
"""
Standalone script for image model training (SDXL and FLUX)
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone, timedelta

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import train_cst
from image_config import create_image_training_files
from core.models.utility_models import ImageModelType
import training_paths as train_paths


def prepare_image_dataset(dataset_zip_path: str, task_id: str, instance_prompt: str = "lora"):
    """Prepare image dataset for training"""
    images_dir = train_paths.get_image_training_images_dir(task_id)
    os.makedirs(images_dir, exist_ok=True)
    
    # Extract dataset
    extract_cmd = f"unzip -q {dataset_zip_path} -d {images_dir}"
    subprocess.run(extract_cmd, shell=True, check=True)
    
    # Create caption files
    for img_file in os.listdir(images_dir):
        if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            caption_file = os.path.splitext(img_file)[0] + '.txt'
            caption_path = os.path.join(images_dir, caption_file)
            with open(caption_path, 'w') as f:
                f.write(instance_prompt)
    
    print(f"Prepared {len(os.listdir(images_dir))//2} images for training")


def run_image_training(config_path: str, model_type: str, gpu_ids: list[int]):
    """Run the actual image training"""
    if model_type == ImageModelType.SDXL.value:
        script_path = "/app/sd-scripts/sdxl_train_network.py"
    else:  # FLUX
        script_path = "/app/sd-scripts/flux_train_network.py"
    
    # Build accelerate command
    gpu_count = len(gpu_ids)
    if gpu_count > 1:
        cmd = f"accelerate launch --num_processes={gpu_count} --multi_gpu"
    else:
        cmd = "accelerate launch"
    
    cmd += f" {script_path} --config_file {config_path}"
    
    # Set environment variables
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in gpu_ids)
    
    print(f"Running command: {cmd}")
    subprocess.run(cmd, shell=True, env=env, check=True)


def main():
    print("---STARTING IMAGE TRAINING SCRIPT---", flush=True)
    parser = argparse.ArgumentParser(description="Image Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--dataset-zip", required=True, help="Dataset zip file path")
    parser.add_argument("--model-type", required=True, choices=["sdxl", "flux"], help="Model type")
    parser.add_argument("--hours-to-complete", type=float, required=True, help="Hours to complete")
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument("--gpu-ids", type=str, default="0", help="Comma-separated GPU IDs")
    parser.add_argument("--instance-prompt", default="lora", help="Instance prompt for training")
    
    args = parser.parse_args()
    
    # Parse GPU IDs
    gpu_ids = [int(x) for x in args.gpu_ids.split(",")]
    
    # Prepare directories
    for directory in train_cst.AXOLOTL_DIRECTORIES.values():
        os.makedirs(directory, exist_ok=True)
    
    # Calculate end time
    end_time = datetime.now(timezone.utc) + timedelta(hours=args.hours_to_complete - 0.05)
    end_time_str = end_time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Training end time: {end_time_str}", flush=True)
    
    # Prepare dataset
    dataset_path = train_paths.get_image_training_zip_save_path(args.task_id)
    if not os.path.exists(dataset_path):
        shutil.copy(args.dataset_zip, dataset_path)
    
    prepare_image_dataset(dataset_path, args.task_id, args.instance_prompt)
    
    # Count dataset size
    images_dir = train_paths.get_image_training_images_dir(args.task_id)
    dataset_size = len([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    # Create configuration
    config_dir = train_cst.IMAGE_CONTAINER_CONFIG_SAVE_PATH
    config_path = create_image_training_files(
        args.task_id, 
        args.model_type, 
        args.model,
        dataset_size,
        config_dir
    )
    
    # Run training
    try:
        run_image_training(config_path, args.model_type, gpu_ids)
        print(f"Training successfully completed for task {args.task_id}", flush=True)
    except Exception as e:
        print(f"Training failed for task {args.task_id}: {e}", flush=True)
        # Create minimal checkpoint to avoid complete failure
        submission_dir = train_paths.get_checkpoints_output_path(args.task_id, args.expected_repo_name)
        os.makedirs(submission_dir, exist_ok=True)
        with open(os.path.join(submission_dir, "training_failed.txt"), "w") as f:
            f.write(f"Training failed: {str(e)}")


if __name__ == "__main__":
    main()