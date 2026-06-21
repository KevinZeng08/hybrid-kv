
from datetime import datetime
from argparse import ArgumentParser

import json, os
from accelerate import Accelerator
from torch.utils.data import Dataset, DataLoader
import torch
import torch.distributed as dist

from utils import get_worker_class, MileBenchDataset, seed_everything
from omegaconf import OmegaConf
from tqdm import tqdm
import gc
import atexit

def cleanup_distributed():
    """Clean up distributed training resources"""
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception as e:
        print(f"Warning: Error during distributed cleanup: {e}")
    
    # Clean up CUDA
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--data_dir', default='data/MileBench')
    parser.add_argument('--dataset_name', default='data/sample.json')
    parser.add_argument('--model_name', required=True, default="qwen2.5-vl", help="Model name to use for inference.")
    parser.add_argument('--output_dir', default='outputs')
    parser.add_argument('--bsz', default=1, type=int)
    parser.add_argument('--batch-image', default=1, type=int)
    parser.add_argument('--combine_image', default=None, type=int, help='Use combined N images for evaluation.')
    parser.add_argument('--model_configs', default='configs/model_configs.yaml')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--kv_mode', default="origin", choices=["origin", "h2o", "weighted_merge", "pivot_merge", "text_prior_h2o", "text_prior_weighted_merge", "text_prior_pivot_merge", "snapkv", "avg_merge", "mean_h2o", "text_prior_avg_merge", "attn_entropy_TextAVGMerge"])
    parser.add_argument('--hh_ratio', default=0.1, type=float)
    parser.add_argument('--recent_ratio', default=0.1, type=float)
    parser.add_argument('--method', default='hybridkv', choices=['fullkv', 'hybridkv', 'sparsemm', 'lookm', 'madakv', 'snapkv'], help='Method to use for model inference.')
    parser.add_argument('--budget', default=512, type=int, help='Budget for sparse methods.')
    parser.add_argument('--budget_ratio', default=0.1, type=float, help='Budget ratio for sparse methods.')
    args = parser.parse_args()

    head_classify = os.environ.get("HEAD_CLASSIFY", "head_ada")
    budget_alloc = os.environ.get("BUDGET_METHOD", "sparsemm_attn")

    if args.method == "hybridkv":
        args.output_pth = os.path.join(args.output_dir, f"{args.model_name}/{args.method}/{args.budget_ratio}/{head_classify}/{budget_alloc}/{args.dataset_name}/pred.json")
    else:
        args.output_pth = os.path.join(args.output_dir, f"{args.model_name}/{args.method}/{args.budget_ratio}/{args.dataset_name}/pred.json")

    os.makedirs(os.path.dirname(args.output_pth), exist_ok=True)
    return args

def split_data(data):
    '''
    Split the data by the images number
    ex: {
        2: [sample1, ...]
        3: [sample2, ...]
    }
    '''
    data_dict = {}
    for d in data:
        n_img = len(d['task_instance']['images_path'])
        if n_img in data_dict:
            data_dict[n_img].append(d)
        else:
            data_dict[n_img] = [d]
    return data_dict

def save(results, accelerator, args):
    if accelerator.is_main_process:
        if os.path.exists(args.output_pth):
            if not args.overwrite:
                print(f'{args.output_pth} exists. Please pass `overwrite=True` to avoid unwanted overwriting.')
                exit(0)
        json.dump(results, open(args.output_pth, 'w'), ensure_ascii=False, indent=4)

def main(args):
    import torch.distributed as dist
    seed_everything()
    accelerator = Accelerator()
    accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = args.bsz
    accelerator.state.deepspeed_plugin.deepspeed_config['train_batch_size'] = args.bsz * dist.get_world_size()
    accelerator.print(f'{datetime.now()}: Generation of {args.model_name} to {args.dataset_name}')

    ######################### Loading Data #########################
    data_dir = args.data_dir
    dataset_name = args.dataset_name
    combine_image = args.combine_image
    dataset_dir = os.path.join(data_dir, dataset_name)
    img_dir = os.path.join(dataset_dir, 'images')
    model_name = args.model_name
    core_annotation = json.load(
        open(os.path.join(dataset_dir, 
        f'{dataset_name}_combined_{combine_image}.json' 
            if combine_image and combine_image!=1 else f'{dataset_name}.json')))
    # split data by images number
    data_dict = split_data(core_annotation['data'])
    ################################################################

    #################### Initializing Worker ######################
    ratio = 0.1
    os.environ["BUDGET"] = str(args.budget)
    os.environ["BUDGET_RATIO"] = str(args.budget_ratio)
    os.environ["RATIO"] = str(ratio)
    os.environ["METHOD"] = str(args.method)
    worker_class = get_worker_class(args.model_name)
    # breakpoint()
    models_configs = OmegaConf.load(args.model_configs)
    if not models_configs.get(args.model_name):
        print(f"Model config not found for {args.model_name}")
        print(f"Available configs: {list(models_configs.keys())}")
        raise ValueError(f"Model config for {args.model_name} not found in {args.model_configs}")
    config = models_configs[args.model_name]
    config.hh_ratio = args.hh_ratio
    config.recent_ratio = args.recent_ratio
    config.device = str(accelerator.device)
    config.kv_mode = args.kv_mode
    config.method = args.method
    config.budget = args.budget
    config.budget_ratio = args.budget_ratio
    worker = worker_class.from_config(config=config)
    # prepare model for accelerator
    worker.model = accelerator.prepare(worker.model)

    ################################################################

    ###################### Start Generating ########################

    print('Initialization Finished')
    print(f'Predicting {dataset_name} Using {model_name}')
    prediction_results = []
    for n_img, sub_data in data_dict.items():
        print(f'Proceeding {n_img}-length images samples | Num: {len(sub_data)}')
        lc_dataset = MileBenchDataset(
                        annotation=sub_data,
                        task_instructions=core_annotation['meta_data']['task_instruction'],
                        img_dir=img_dir,
                        max_context_len=config.max_context_len,
                        n_tokens_per_image=config.n_tokens_per_image,
                        tokenizer=worker.tokenizer,
                        dataset_name=dataset_name,
                        combine_image=combine_image,
                        )
        lc_dataloader = DataLoader(dataset=lc_dataset,
                                batch_size=max(int(args.batch_image/n_img),1),
                                shuffle=False,
                                num_workers=8,
                                collate_fn=lc_dataset.collate_fn)
        lc_dataloader = accelerator.prepare_data_loader(lc_dataloader, device_placement=False)

        # start inference
        for batch in tqdm(lc_dataloader) if accelerator.is_main_process else lc_dataloader:
            outputs = worker(device=accelerator.device, **batch) # list[dict], with the key "answer" added to each item
            all_predictions = accelerator.gather_for_metrics(outputs)
            prediction_results.extend(all_predictions)
        # gather all results
        accelerator.wait_for_everyone()
        # remove the repetition
        prediction_results = list({item['sample_id']: item for item in prediction_results}.values())
        print(f'Generation done {len(prediction_results)}')
        gc.collect(); torch.cuda.empty_cache()
    ################################################################

    ######################### Save Result ##########################
    save(prediction_results, accelerator, args)
    ################################################################
    
    ######################### Cleanup ##########################
    # Clean up distributed processes
    accelerator.wait_for_everyone()
    
    # Clean up GPU memory
    if hasattr(worker, 'model'):
        del worker.model
    del worker
    gc.collect()
    torch.cuda.empty_cache()
    
    # Clean up distributed group properly
    try:
        accelerator.free_memory()
    except Exception as e:
        print(f"Warning: Error during accelerator cleanup: {e}")
    
    # Register cleanup function for program exit
    atexit.register(cleanup_distributed)
    ################################################################


if __name__ == '__main__':
    args = parse_args()
    try:
        main(args)
    except KeyboardInterrupt:
        print("Interrupted by user")
        cleanup_distributed()
    except Exception as e:
        print(f"Error during execution: {e}")
        cleanup_distributed()
        raise
    finally:
        cleanup_distributed()
