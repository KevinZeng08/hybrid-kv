#!/bin/bash

# source $HOME/anaconda3/bin/activate /users/anaconda3/envs/milebench

export TOKENIZERS_PARALLELISM=false

GEN_SCRIPT_PATH=generate.py
EVAL_SCRIPT_PATH=evaluate.py
DATA_DIR=/home/zbw/huggingface/milebench
MODEL_CONFIG_PATH=configs/qwen2_5_vl_model_configs.yaml
gpu_num=1

KV_MODE=attn_entropy_TextAVGMerge  
HH_R=0.1
RECENT_R=0.1
MODEL=qwen2.5-vl-3b
export MODEL_TYPE=${MODEL}

methods=("hybridkv")
budget_ratios=(0.1)
datasets=("CLEVR-Change" "DocVQA" "MMCoQA" "MultiModalQA" "SlideVQA" "Spot-the-Diff" "WebQA" "WikiVQA")

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_HOME=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=2
head_classify="head_ada"
budget_method="head_ada"
export BUDGET_METHOD=${budget_method}
export HEAD_CLASSIFY=${head_classify}

for method in ${methods[@]}; do
    for budget_ratio in ${budget_ratios[@]}; do

        for dataset_name in ${datasets[@]}; do
            # Set batch size: max(int(batch_image/n_img),1)
            if [ ${dataset_name} = "MMCoQA" ] || [ ${dataset_name} = "NeedleInAHaystack" ] || [ ${dataset_name} = "GPR1200" ]
            then
                BATCH_SIZE=1
            else
                BATCH_SIZE=24 # to be 24
            fi

            mkdir -p logs/image/${model}

            # Start generating
        
            accelerate launch --config_file ./configs/accelerate_configs.yaml \
                --main_process_port 29595  \
                --num_machines 1 \
                --machine_rank 0 \
                --num_processes ${gpu_num} \
                --deepspeed_multinode_launcher standard \
                \
                ${GEN_SCRIPT_PATH} \
                --data_dir ${DATA_DIR} \
                --dataset_name ${dataset_name}  \
                --model_name ${MODEL} \
                --output_dir outputs \
                --batch-image ${BATCH_SIZE} \
                --model_configs ${MODEL_CONFIG_PATH} \
                --overwrite \
                --kv_mode ${KV_MODE} \
                --method ${method} \
                --budget_ratio ${budget_ratio}
                # >> logs/${model}/${dataset_name}.log

            # Start evaluating
            python ${EVAL_SCRIPT_PATH} \
                --data-dir ${DATA_DIR} \
                --dataset ${dataset_name} \
                --result-dir outputs/${MODEL}/${method}/${budget_ratio}/${head_classify}/${budget_method}

            # dump score_all
            python score.py \
                --result-dir outputs \
                --models ${MODEL}/${method}/${budget_ratio}/${head_classify}/${budget_method} # models to eval
        done
    done
done
