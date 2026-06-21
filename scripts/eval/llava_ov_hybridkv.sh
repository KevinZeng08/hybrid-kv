ratios=(0.1)
budget_ratios=(0.1)
methods=("hybridkv")
budgets=(1024)
mask_ratio=0.1 # only used for "mask" / "mask_random"
model_type=llava_hf

limit=200
num_frame=64
tasks=("videochatgpt_temporal" "videochatgpt_gen" "videochatgpt_consistency")

head_classify="head_ada"
budget_method="head_ada"
export HEAD_CLASSIFY=${head_classify}
export BUDGET_METHOD=${budget_method} # for hybridkv
export MODEL_TYPE=${model_type}
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0
for budget in ${budgets[@]}; do
    for ratio in ${ratios[@]}; do
        for budget_ratio in ${budget_ratios[@]}; do
            for task in ${tasks[@]}; do
                echo "Running task: ${task}, budget: ${budget}, ratio: ${ratio}, mask_ratio: ${mask_ratio}, budget_ratio: ${budget_ratio}"
                for method in ${methods[@]}; do
        
                    export METHOD=${method}
                    export BUDGET=${budget}
                    export BUDGET_RATIO=${budget_ratio}
                    export RATIO=${ratio}
                    export MASK_RATIO=${mask_ratio}
                    export BUDGET_METHOD=${budget_method} # for hybridkv

                    export DECORD_EOF_RETRY_MAX=20480
                    # export CUDA_LAUNCH_BLOCKING=1
                    accelerate launch --num_processes 1 --main_process_port 54939 -m lmms_eval \
                        --model ${model_type} \
                        --model_args pretrained=llava-hf/llava-onevision-qwen2-7b-ov-hf,max_frames_num=${num_frame},device_map=auto,dtype=bfloat16,attn_implementation=flash_attention_2 \
                        --tasks ${task} \
                        --batch_size 1 \
                        --log_samples \
                        --log_samples_suffix llava_ov \
                        --output_path ./llava_logs/${task}/${method}/${num_frame}/${budget_ratio}/${budget_method}/${head_classify} \
                        --gen_kwargs temperature=0 \
                        --limit ${limit}
                done
            done
        done
    done
done
