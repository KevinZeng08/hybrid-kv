# cd /path/to/lmms-eval
# python3 -m pip install -e .;


# python3 -m pip install flash-attn --no-build-isolation;
# python3 -m pip install torchvision einops timm sentencepiece;


TASK=$1
echo $TASK
TASK_SUFFIX="${TASK//,/_}"
echo $TASK_SUFFIX

accelerate launch --num_processes 1 --main_process_port 12380 -m lmms_eval \
    --model internvl3 \
    --model_args pretrained=OpenGVLab/InternVL3-8B-hf \
    --tasks $TASK \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix $TASK_SUFFIX \
    --output_path ./internvl_logs/