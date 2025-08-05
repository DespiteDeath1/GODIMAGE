from model_utility import get_model_architecture, get_model_num_params, get_use_liger, disable_flash_attention, get_gradient_checkpointing, get_gpu_count
from copy import deepcopy


DPO_CONFIG = {
    "0_1_b": {
        "lr": 1.5e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 20,
        "beta": 0.15
    },
    "1_2_b": {
        "lr": 1e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 16,
        "beta": 0.12
    },
    "2_4_b": {
        "lr": 7e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 16,
        "use_lora": True,
        "beta": 0.1
    },
    "4_5_b": {
        "lr": 6.5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 16,
        "use_lora": True,
        "beta": 0.1
    },
    "5_9_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 12,
        "use_lora": True,
        "beta": 0.08
    },
    "9_12_b": {
        "lr": 5.5e-6,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 40,
        "gradient_checkpointing": False,
        "beta": 0.08
    },
    "12_14_b": {
        "lr": 9e-6,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 32,
        "gradient_checkpointing": False,
        "beta": 0.06
    },
    "14_15_b": {
        "lr": 9e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 24,
        "gradient_checkpointing": False,
        "beta": 0.06
    },
    "15_40_b": {
        "lr": 8.5e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 20,
        "gradient_checkpointing": False,
        "beta": 0.05
    },
    "40_80_b": {
        "lr": 8e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 12,
        "gradient_checkpointing": False,
        "beta": 0.04
    }        
}

for key in DPO_CONFIG:
    DPO_CONFIG[key]["label"] = key
    

def get_config(param_nums: int) -> dict:
    result = None
    if param_nums < 1_000_000_000:
        result = DPO_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        result = DPO_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        result = DPO_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        result = DPO_CONFIG["4_5_b"]
    elif param_nums < 9_000_000_000:
        result = DPO_CONFIG["5_9_b"]
    elif param_nums < 12_000_000_000:
        result = DPO_CONFIG["9_12_b"]
    elif param_nums < 14_000_000_000:
        result = DPO_CONFIG["12_14_b"]
    elif param_nums < 15_000_000_000:  
        result = DPO_CONFIG["14_15_b"]
    elif param_nums < 35_000_000_000:
        result = DPO_CONFIG["15_40_b"]
    elif param_nums < 80_000_000_000:
        result = DPO_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported")
        result = {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True,
            "beta": 0.1
        }
    if param_nums < 4_000_000_000 and param_nums > 1_330_000_000:
        result["gpu_count"] = 2
    if param_nums > 13_330_000_000:
        result["gpu_count"] = 8
    return result


def get_warmup_steps_by_size(param_nums: int) -> int:
    if param_nums < 4_000_000_000:
        return 100
    elif param_nums < 12_000_000_000:
        return 150
    else:
        return 200


def get_adaptive_beta(model_name: str, default_beta: float) -> float:
    if "llama" in model_name.lower():
        return default_beta * 0.8
    elif "mistral" in model_name.lower():
        return default_beta * 0.9
    elif "qwen" in model_name.lower():
        return default_beta * 1.1
    return default_beta


def get_lora_config_by_size(param_nums: int) -> dict:
    if param_nums < 4_000_000_000:
        return {"r": 128, "alpha": 256}
    elif param_nums < 12_000_000_000:
        return {"r": 192, "alpha": 384}
    elif param_nums < 20_000_000_000:
        return {"r": 256, "alpha": 512}
    else:
        return {"r": 384, "alpha": 768}


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
        "disable_fa",
        "warmup_steps",
        "beta",
        "lora_r",
        "lora_alpha"
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key {key} not found in config")
    gpu_nums = get_gpu_count()
    start_cmd = "python"
    run_type = config.get("distributed", "ddp")
    if gpu_nums > 1 and run_type == "ddp":
        start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    elif run_type == "ds":
        start_cmd = f"deepspeed"

    template = (
        start_cmd
        + """ train_dpo.py \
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
    --save_strategy no \
    --logging_steps 5 \
    --learning_rate {learning_rate} \
    --weight_decay 0.01 \
    --warmup_steps {warmup_steps} \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs "{\\"min_lr_rate\\": {min_lr_rate}}" \
    --tf32 True \
    --gradient_checkpointing {gradient_checkpointing} \
    --optim {optimizer} \
    --use_liger {use_liger} --disable_fa {disable_fa} \
    --beta {beta}"""
    )

    if config.get("use_lora", False):
        template += (
            " --use_peft --lora_r {lora_r} --lora_alpha {lora_alpha} --lora_target_modules all-linear"
        )

    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    for key, value in config.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_config(param_nums)
    warmup_steps = get_warmup_steps_by_size(param_nums)
    lora_config = get_lora_config_by_size(param_nums)
    
    adaptive_beta = get_adaptive_beta(model_name, config.get("beta", 0.1))
    
    run_config = {
        "epoch_num": 2,
        "batch_size": config["batch_size"],
        "learning_rate": config["lr"],
        "min_lr_rate": 0.05,
        "use_liger": get_use_liger(model_architecture),
        "optimizer": "paged_adamw_8bit",
        "use_lora": config.get("use_lora", False),
        "disable_fa": disable_flash_attention(model_architecture, model_name),
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": get_gradient_checkpointing(model_name),
        "gradient_accumulation_steps": 1,
        "warmup_steps": warmup_steps,
        "beta": adaptive_beta,
        "lora_r": lora_config["r"],
        "lora_alpha": lora_config["alpha"]
    }
    
    # Model-specific optimizations
    if "llama" in model_name.lower():
        run_config["learning_rate"] *= 0.8
        run_config["optimizer"] = "adamw_torch_fused" if param_nums < 15_000_000_000 else "paged_adamw_8bit"
    elif "mistral" in model_name.lower() or "mixtral" in model_name.lower():
        run_config["gradient_accumulation_steps"] = 2
    elif "qwen" in model_name.lower():
        run_config["learning_rate"] *= 0.9
        if param_nums > 20_000_000_000:
            run_config["batch_size"] = max(2, run_config["batch_size"] // 2)
            run_config["gradient_accumulation_steps"] = 8
    
    if not config.get("gradient_checkpointing", True):
        run_config["gradient_checkpointing"] = False
    
    # Dynamic batch size optimization
    total_batch_size = run_config["batch_size"] * run_config["gpu_nums"]
    target_batch = 96 if param_nums < 10_000_000_000 else 64
    if total_batch_size < target_batch:
        run_config["gradient_accumulation_steps"] = min(8, int(target_batch / total_batch_size))
        
    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])
    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 3
    train_request["min_steps"] = 80
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = 400
    
    return {
        "train_request": train_request,
        "run_cmd": run_cmd
    }