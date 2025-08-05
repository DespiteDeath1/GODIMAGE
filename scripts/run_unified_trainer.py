#!/usr/bin/env python3
"""
Unified trainer entry point that handles both text and image tasks
"""

import argparse
import json
import os
import subprocess
import sys

from core.models.utility_models import TaskType, ImageModelType


def main():
    parser = argparse.ArgumentParser(description="Unified Training Entry Point")
    parser.add_argument("--task-type", required=True, help="Type of task")
    parser.add_argument("--task-config", required=True, help="Path to task configuration JSON")
    
    args = parser.parse_args()
    
    # Load task configuration
    with open(args.task_config, 'r') as f:
        task_config = json.load(f)
    
    # Route to appropriate trainer
    if args.task_type == TaskType.IMAGETASK.value:
        cmd = [
            "python", "image_trainer.py",
            "--task-id", task_config["task_id"],
            "--model", task_config["model"],
            "--dataset-zip", task_config["dataset_zip"],
            "--model-type", task_config.get("model_type", ImageModelType.SDXL.value),
            "--hours-to-complete", str(task_config["hours_to_complete"]),
            "--expected-repo-name", task_config.get("expected_repo_name", ""),
            "--gpu-ids", ",".join(map(str, task_config.get("gpu_ids", [0])))
        ]
    else:
        # Text tasks use the existing text_trainer.py
        cmd = [
            "python", "text_trainer.py",
            "--task-id", task_config["task_id"],
            "--model", task_config["model"],
            "--dataset", task_config["dataset"],
            "--dataset-type", json.dumps(task_config["dataset_type"]),
            "--task-type", args.task_type,
            "--file-format", task_config.get("file_format", "s3"),
            "--hours-to-complete", str(task_config["hours_to_complete"]),
            "--expected-repo-name", task_config.get("expected_repo_name", "")
        ]
    
    # Execute the appropriate trainer
    result = subprocess.run(cmd, capture_output=False, text=True)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()