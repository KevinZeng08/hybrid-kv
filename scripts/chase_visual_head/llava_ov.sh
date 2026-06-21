#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
export DESIGN_FOR_HEAD=True
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 ./visual_head/llava_ov_visual_head.py