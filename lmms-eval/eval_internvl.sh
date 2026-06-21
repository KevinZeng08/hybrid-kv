export CUDA_VISIBLE_DEVICES=0,2
export PYTHONPATH=$PYTHONPATH:/home/zbw/research/ShadowKV

TASK=videomme,longvideobench_val_v
echo $TASK
TASK_SUFFIX="${TASK//,/_}"
echo $TASK_SUFFIX

limit=50
num_frame=128

accelerate launch --num_processes 2 --main_process_port 12380 -m lmms_eval \
    --model internvl3_devikv \
    --model_args "pretrained=OpenGVLab/InternVL3-8B-hf,num_frame=$num_frame,modality=video" \
    --tasks $TASK \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix $TASK_SUFFIX \
    --output_path ./logs/internvl_devikv \
    --limit $limit