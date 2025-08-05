FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    unzip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgoogle-perftools4 \
    libtcmalloc-minimal4 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
RUN pip install --no-cache-dir \
    torch==2.1.2 \
    torchvision==0.16.2 \
    torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121

# Install training dependencies
RUN pip install --no-cache-dir \
    transformers==4.38.2 \
    diffusers==0.27.2 \
    accelerate==0.27.2 \
    datasets==2.18.0 \
    huggingface-hub==0.21.4 \
    safetensors==0.4.2 \
    xformers==0.0.23.post1 \
    bitsandbytes==0.42.0 \
    peft==0.9.0 \
    tqdm \
    tensorboard \
    wandb \
    opencv-python \
    Pillow \
    scipy \
    scikit-image

# Install additional optimization libraries
RUN pip install --no-cache-dir \
    lion-pytorch==0.1.4 \
    prodigyopt==1.0 \
    dadaptation==3.1 \
    schedulefree==1.2 \
    lycoris-lora==2.2.0 \
    toml

# Clone and install sd-scripts
WORKDIR /app
RUN git clone https://github.com/kohya-ss/sd-scripts.git \
    && cd sd-scripts \
    && git checkout tags/v0.8.7

# Install sd-scripts requirements
WORKDIR /app/sd-scripts
RUN pip install --no-cache-dir -r requirements.txt

# Create directories
RUN mkdir -p /app/outputs \
    /app/checkpoints \
    /dataset/configs \
    /dataset/images \
    /app/flux \
    /workspace/scripts \
    /cache/models \
    /cache/datasets \
    /cache/hf_cache \
    /cache/wandb_logs

# Copy training scripts
COPY scripts/image_trainer.py /workspace/scripts/
COPY scripts/image_config.py /workspace/scripts/
COPY scripts/run_unified_trainer.py /workspace/scripts/
COPY scripts/training_paths.py /workspace/scripts/
COPY scripts/train_cst.py /workspace/scripts/
COPY scripts/model_utility.py /workspace/scripts/
COPY scripts/customized_trainer.py /workspace/scripts/
COPY scripts/entrypoint_image.sh /workspace/scripts/

# Copy core modules
COPY scripts/core /workspace/scripts/core
COPY scripts/training_paths.py /workspace/scripts/
COPY scripts/trainer_downloader.py /workspace/scripts/

# Set working directory
WORKDIR /workspace/scripts

# Make entrypoint executable
RUN chmod +x /workspace/scripts/entrypoint_image.sh

# Set environment variables for caching
ENV HF_HOME=/cache/hf_cache
ENV WANDB_DIR=/cache/wandb_logs
ENV WANDB_CACHE_DIR=/cache/wandb_logs
ENV TRANSFORMERS_CACHE=/cache/hf_cache
ENV DIFFUSERS_CACHE=/cache/hf_cache

# Enable memory efficient attention
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Set entrypoint
ENTRYPOINT ["/workspace/scripts/entrypoint_image.sh"]