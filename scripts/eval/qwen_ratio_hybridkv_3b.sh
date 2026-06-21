ratios=(0.1)
budget_ratios=(0.1)
methods=("hybridkv")
budgets=(1024)
mask_ratio=0.1 # only used for "mask" / "mask_random"
model_type="qwen2_5_vl-3b"

limit=200
num_frame=64
tasks=("nextqa_oe_test" "vatex_test")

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

                    export DECORD_EOF_RETRY_MAX=20480
                    # export CUDA_LAUNCH_BLOCKING=1
                    accelerate launch --num_processes 1 --main_process_port 54483 -m lmms_eval \
                        --model qwen2_5_vl \
                        --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_num_frames=${num_frame},attn_implementation=flash_attention_2,method=${method},budget=${budget},ratio=${ratio},mask_ratio=${mask_ratio} \
                        --tasks ${task} \
                        --batch_size 1 \
                        --log_samples \
                        --log_samples_suffix qwen2_5_vl \
                        --output_path ./logs/${task}/${method}/${num_frame}/${budget_ratio}/${budget_method}/${head_classify} \
                        --gen_kwargs temperature=0 \
                        --limit ${limit}
                done
            done
        done
    done
done
