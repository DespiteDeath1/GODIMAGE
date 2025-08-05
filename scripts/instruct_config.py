from model_utility import get_model_architecture, get_model_num_params, get_use_liger, disable_flash_attention, get_data_size, get_gpu_count
from copy import deepcopy
import math


FIXED_BS_CONFIG = {
    "EleutherAI/gpt-neo-1.3B": {"batch_size": 36},
    "EleutherAI/gpt-neo-125m": {"batch_size": 48},
    "bigscience/bloom-560m": {"batch_size": 10},
    "facebook/opt-1.3b" : {"batch_size": 38},
    "facebook/opt-350m": {"batch_size": 36},
    "facebook/opt-125m": {"batch_size": 48},
}

INSTRUCT_CONFIG = {
    "0_1_b": {
        "lr": 0.00015,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 160,
        "use_lora": False,
        "scheduler": "cosine_with_restarts"
    },
    "1_2_b": {
        "lr": 0.00012,
        "distributed": "ddp",
        "gpu_count": 1,
        "use_lora": False,
        "batch_size": 120,
        "scheduler": "cosine_with_restarts"
    },
    "2_4_b": {
        "lr": 8e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 56,
        "scheduler": "polynomial"
    },
    "4_5_b": {
        "lr": 7.5e-5,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 48,
        "scheduler": "polynomial"
    },
    "5_9_b": {
        "lr": 4e-5,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 32,
        "scheduler": "cosine"
    },
    "9_12_b": {
        "lr": 1.2e-4,
        "distributed": "ddp",
        "gpu_count": 2,
        "use_lora": True,
        "batch_size": 40,
        "scheduler": "cosine"
    },
    "12_15_b": {
        "lr": 1.1e-4,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 36,
        "scheduler": "cosine"
    },
    "15_40_b": {
        "lr": 9e-5,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 24,
        "scheduler": "cosine"
    },
    "40_80_b": {
        "lr": 8e-5,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 12,
        "scheduler": "cosine"
    }        
}

for key in INSTRUCT_CONFIG:
    INSTRUCT_CONFIG[key]["label"] = key
    

def get_instruct_config(param_nums: int) -> dict:
    result = {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True,
            "scheduler": "cosine"
        }
    if param_nums < 1_000_000_000:
        result = INSTRUCT_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        result = INSTRUCT_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        result = INSTRUCT_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        result = INSTRUCT_CONFIG["4_5_b"]
    elif param_nums < 9_000_000_000:
        result = INSTRUCT_CONFIG["5_9_b"]
    elif param_nums < 12_000_000_000:
        result = INSTRUCT_CONFIG["9_12_b"]
    elif param_nums < 15_000_000_000:  
        result = INSTRUCT_CONFIG["12_15_b"]
    elif param_nums < 35_000_000_000:
        result = INSTRUCT_CONFIG["15_40_b"]
    elif param_nums < 80_000_000_000:
        result = INSTRUCT_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported")
    result = deepcopy(result)
    if param_nums < 9_000_000_000 and param_nums > 8_000_000_000:
        result["batch_size"] = int(2 * result["batch_size"] / 3)
    return result


def get_warmup_steps_by_size(param_nums: int) -> int:
    if param_nums < 4_000_000_000:
        return 100
    elif param_nums < 12_000_000_000:
        return 150
    else:
        return 200


def get_adaptive_lr(base_lr: float, model_name: str, param_nums: int) -> float:
    # Model-specific optimizations
    if "llama" in model_name.lower():
        return base_lr * 0.8
    elif "mistral" in model_name.lower():
        return base_lr * 0.9
    elif "qwen" in model_name.lower():
        return base_lr * 0.85
    elif "gemma" in model_name.lower():
        return base_lr * 0.7
    elif "phi" in model_name.lower():
        return base_lr * 1.2
    return base_lr


def get_scheduler_config(scheduler_type: str) -> dict:
    configs = {
        "cosine": {"lr_scheduler_type": "cosine"},
        "cosine_with_restarts": {"lr_scheduler_type": "cosine_with_restarts", "lr_scheduler_kwargs": '{"num_cycles": 2}'},
        "polynomial": {"lr_scheduler_type": "polynomial", "lr_scheduler_kwargs": '{"power": 2.0}'},
    }
    return configs.get(scheduler_type, configs["cosine"])


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
        "use_lora",
        "packing",
        "disable_fa",
        "warmup_steps",
        "scheduler_type",
        "scheduler_kwargs"
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key {key} not found in config")

    gpu_nums = get_gpu_count()
    start_cmd = "python"
    run_type = config["distributed"]
    if gpu_nums > 1 and run_type == "ddp":
        start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    elif run_type == "ds":
        start_cmd = f"deepspeed"

    template = (
        start_cmd
        + """ train_instruct.py \
    --request_path {request_path} \
    --bf16 True \
    --report_to wandb \
    --output_dir {output_dir} \
    --num_train_epochs {epoch_num} \
    --per_device_train_batch_size {batch_size} \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps {gradient_accumulation_steps} \
    --eval_accumulation_steps 1 \
    --eval_strategy no \
    --save_strategy epoch \
    --logging_steps 5 \
    --learning_rate {learning_rate} \
    --weight_decay 0.01 \
    --warmup_steps {warmup_steps} \
    --lr_scheduler_type {scheduler_type} \
    --lr_scheduler_kwargs "{scheduler_kwargs}" \
    --tf32 True \
    --gradient_checkpointing {gradient_checkpointing} \
    --optim {optimizer} \
    --use_liger {use_liger} \
    --packing {packing} --disable_fa {disable_fa}"""
    )
    
    if config.get("min_lr_rate"):
        template = template.replace("--lr_scheduler_kwargs \"{scheduler_kwargs}\"", 
                                  "--lr_scheduler_kwargs \"{{\\\"min_lr_rate\\\": {min_lr_rate}}}\"")
    
    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    if config["use_lora"]:
        template = template + """ --use_lora True"""

    for key, value in config.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_instruct_config(param_nums)
    warmup_steps = get_warmup_steps_by_size(param_nums)
    scheduler_config = get_scheduler_config(config.get("scheduler", "cosine"))
    
    base_lr = config["lr"]
    adaptive_lr = get_adaptive_lr(base_lr, model_name, param_nums)
    
    run_config = {
        "epoch_num": 2,
        "batch_size": config["batch_size"],
        "learning_rate": adaptive_lr,
        "min_lr_rate": 0.05,
        "use_liger": get_use_liger(model_architecture),
        "optimizer": "paged_adamw_8bit",
        "use_lora": config.get("use_lora", False),
        "disable_fa": disable_flash_attention(model_architecture, model_name),
        "packing": False,
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": "True",
        "gradient_accumulation_steps": 2,
        "warmup_steps": warmup_steps,
        "scheduler_type": scheduler_config["lr_scheduler_type"],
        "scheduler_kwargs": scheduler_config.get("lr_scheduler_kwargs", "")
    }

    # Advanced batch size optimization
    if param_nums < 4_000_000_000:
        data_size = get_data_size(train_info["request_path"]) if "request_path" in train_info else 10000
        if data_size < 5000:
            run_config["batch_size"] = min(run_config["batch_size"], 64)
        elif data_size > 50000:
            run_config["batch_size"] = int(run_config["batch_size"] * 1.2)

    if model_name in FIXED_BS_CONFIG:
        run_config["batch_size"] = FIXED_BS_CONFIG[model_name]["batch_size"]
    
    # Architecture-specific optimizations
    if model_architecture.strip().lower() in ["gptneoxforcausallm", "gptjforcausallm"]:
        run_config["batch_size"] = int(run_config["batch_size"] // 2)
        run_config["gradient_accumulation_steps"] = 4
    elif model_architecture.strip().lower() in ["phiforcausallm", "falconforcausallm"]:
        run_config["batch_size"] = int(run_config["batch_size"] // 2.5)
        run_config["learning_rate"] *= 1.2
    
    # Model-specific optimizations
    if "pythia" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 1.8)
        run_config["warmup_steps"] = int(warmup_steps * 1.5)
    elif "phi" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 4)
        run_config["learning_rate"] *= 1.3
    elif "bloom" in model_name.lower():
        run_config["batch_size"] = max(8, int(run_config["batch_size"] / 3))
    elif "mistral" in model_name.lower():
        run_config["batch_size"] = int(3 * run_config["batch_size"] / 4)
        run_config["optimizer"] = "adamw_torch_fused" if param_nums < 15_000_000_000 else "paged_adamw_8bit"
    elif "falcon" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 2)
    
    # Dynamic gradient accumulation
    data_per_step = run_config["batch_size"] * run_config["gpu_nums"]
    target_batch = 128 if param_nums < 10_000_000_000 else 64
    run_config["gradient_accumulation_steps"] = max(1, int(target_batch / data_per_step))
    
    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])
    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 3
    train_request["min_steps"] = 100
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = 300
    
    return {
        "train_request": train_request,
        "run_cmd": run_cmd
    }