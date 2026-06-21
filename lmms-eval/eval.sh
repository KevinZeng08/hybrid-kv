# Example evaluation script
num_frame=128
# benchmark_name="videomme,longvideobench_val_v"
benchmark_name="detailed_test"
# benchmark_name="mlvu_dev"
attn_mode="multimodal"
limit=50 # only for testing
sparse_budget=2048
export CUDA_VISIBLE_DEVICES=0,2
export PYTHONPATH=$PYTHONPATH:/home/zbw/research/ShadowKV

accelerate launch --num_processes 2 -m lmms_eval \
    --model qwen2_5_vl_devikv \
    --model_args "pretrained=Qwen/Qwen2.5-VL-7B-Instruct,max_num_frames=$num_frame,attn_implementation=flash_attention_2,attn_mode=$attn_mode,sparse_budget=$sparse_budget" \
    --tasks $benchmark_name \
    --batch_size 1 \
    --log_samples \
    --output_path ./logs/qwen2_5_vl_devikv/$benchmark_name \
    --limit $limit