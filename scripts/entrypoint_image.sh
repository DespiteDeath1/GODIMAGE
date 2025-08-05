#!/bin/bash
set -e

echo "*****Running image trainer"

# Set up environment
export PYTHONPATH=/workspace/scripts:/app/sd-scripts:$PYTHONPATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4

# Run image trainer directly since this is image-specific entrypoint
python -m image_trainer "$@"