import os
import time
import torch
import argparse
import json
import random
import glob
import decord
import base64
from io import BytesIO

import numpy as np
from decord import VideoReader, cpu
from transformers import AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration as BaseModel
from transformers import LlavaOnevisionForConditionalGeneration as BaseLlavaModel
from PIL import Image
from hybridkv.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as VidKOModel
from hybridkv.modeling_llava_onevision import LlavaOnevisionForConditionalGeneration as HybridKVLlavaModel

from hybridkv.monkeypatch import replace_qwen, replace_llava_onevision
from hybridkv.baseline_utils import DynamicCacheSplitHeadFlatten
from hybridkv.hybridkv_utils import HybridKVCache
from hybridkv.hybridkv_cpu import HybridKVCache_CPU
from transformers import DynamicCache

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    print("Failed to import qwen_vl_utils")

HF_HOME = os.environ["HF_HOME"]
MM_INPUT_PATH = {
    'videochatgpt': f'{HF_HOME}/videochatgpt/Test_Videos',
    'vatex': f'{HF_HOME}/vatex_test'
}

SYSTEM_PROMPT = {
    'videochatgpt': 'You are a helpful assistant.',
    'vatex': 'You are a helpful assistant.',
}

USER_PROMPT = {
    'videochatgpt': "You are given a sequence of equally spaced video frames. Based on these frames, imagine the full video and provide a detailed description of what is happening in more than three sentences.",
    # 'vatex': 'Provide a brief single-sentence caption for the last video below. Do not give any reasoning, just the caption. You must follow the captioning style of the preceding videos. Do not start your response with "Output:", just provide the caption.'
    'vatex': "Here are equally spaced frames from a video. Based on these frames, imagine the video and provide a detailed, faithful description of it in more than three sentences."
}
max_pixels = 1605632
min_pixels = 200704

DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"
# Default chat for llava-hf/llava-1.5 models: https://huggingface.co/collections/llava-hf/llava-15-65f762d5b6941db5c2ba07e0
VICUNA_CHAT_TEMPLATE = "{% for message in messages %}{% if loop.index0 == 0 %}A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {{ message['content'] }} {% elif message['role'] == 'user' %}USER: {{ message['content'] }} {% else %} ASSISTANT: {{ message['content'] }}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"

def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
seed_everything()

def load_video(video_path, max_frames_num):
    if type(video_path) == str:
        vr = VideoReader(video_path, ctx=cpu(0))
    else:
        vr = VideoReader(video_path[0], ctx=cpu(0))
    total_frame_num = len(vr)
    uniform_sampled_frames = np.linspace(0, total_frame_num - 1, max_frames_num, dtype=int)
    frame_idx = uniform_sampled_frames.tolist()
    spare_frames = vr.get_batch(frame_idx).asnumpy()
    return spare_frames  # (frames, height, width, channels)

def sample_multimodal_inputs(dataset_name, num_samples):
    """Sample random multimodal inputs from specified dataset"""
    if dataset_name not in MM_INPUT_PATH:
        raise ValueError(f"Dataset '{dataset_name}' not found in MM_INPUT_PATH. Available datasets: {list(MM_INPUT_PATH.keys())}")

    dataset_path = MM_INPUT_PATH[dataset_name]
    if not os.path.exists(dataset_path):
        raise ValueError(f"Dataset path '{dataset_path}' does not exist")

    # Get all video files in the dataset path
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.webm']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(dataset_path, ext)))
        video_files.extend(glob.glob(os.path.join(dataset_path, '**', ext), recursive=True))

    if len(video_files) < num_samples:
        print(f"Warning: Only {len(video_files)} video files found, but {num_samples} samples requested. Will reuse some files.")
        # If we have fewer files than samples, repeat the list
        video_files = (video_files * ((num_samples // len(video_files)) + 1))[:num_samples]
    else:
        # Randomly sample without replacement
        video_files = random.sample(video_files, num_samples)

    return video_files

def generate_sample_questions(dataset_name):
    """Generate different questions for variety based on dataset"""
    if dataset_name in USER_PROMPT:
        return USER_PROMPT[dataset_name]
    else:
        raise NotImplementedError

def get_size_of_cache(cache):
    """Calculate the total size of KV cache in bytes"""
    if isinstance(cache, (DynamicCache, DynamicCacheSplitHeadFlatten)):
        value_cache = cache.value_cache
        key_cache = cache.key_cache
        size_in_bytes = 0
        for value in value_cache:
            size_in_bytes += value.element_size() * value.nelement()
        for key in key_cache:
            size_in_bytes += key.element_size() * key.nelement()
        return size_in_bytes
    elif isinstance(cache, (HybridKVCache, HybridKVCache_CPU)):
        return get_hybridkv_cache_size(cache)
    else:
        return 0

def get_hybridkv_cache_size(cache):
    """Calculate the total size of HybridKV cache in bytes including GPU and CPU parts"""
    return get_hybridkv_cache_size_detailed(cache)['total_size']

def get_hybridkv_cache_size_detailed(cache):
    """Calculate detailed size breakdown of HybridKV cache"""
    gpu_size = 0
    cpu_size = 0
    
    # 1. GPU KV Cache (main cache buffers)
    if hasattr(cache, 'key_cache') and cache.key_cache:
        for layer_cache in cache.key_cache:
            if isinstance(layer_cache, list):
                for head_cache in layer_cache:
                    if head_cache is not None:
                        gpu_size += head_cache.element_size() * head_cache.nelement()
            elif layer_cache is not None:
                gpu_size += layer_cache.element_size() * layer_cache.nelement()
    
    if hasattr(cache, 'value_cache') and cache.value_cache:
        for layer_cache in cache.value_cache:
            if isinstance(layer_cache, list):
                for head_cache in layer_cache:
                    if head_cache is not None:
                        gpu_size += head_cache.element_size() * head_cache.nelement()
            elif layer_cache is not None:
                gpu_size += layer_cache.element_size() * layer_cache.nelement()
    
    # 2. Pruned KV Cache (may be on GPU or CPU)
    if hasattr(cache, 'pruned_k_cache') and cache.pruned_k_cache:
        for pruned_cache in cache.pruned_k_cache:
            if pruned_cache is not None:
                if pruned_cache.device.type == 'cuda':
                    gpu_size += pruned_cache.element_size() * pruned_cache.nelement()
                else:
                    cpu_size += pruned_cache.element_size() * pruned_cache.nelement()
                
    if hasattr(cache, 'pruned_v_cache') and cache.pruned_v_cache:
        for pruned_cache in cache.pruned_v_cache:
            if pruned_cache is not None:
                if pruned_cache.device.type == 'cuda':
                    gpu_size += pruned_cache.element_size() * pruned_cache.nelement()
                else:
                    cpu_size += pruned_cache.element_size() * pruned_cache.nelement()
    
    # 3. Offload KV Cache (usually CPU, but check device)
    if hasattr(cache, 'offload_k_cache') and cache.offload_k_cache:
        for offload_cache in cache.offload_k_cache:
            if offload_cache is not None:
                if offload_cache.device.type == 'cuda':
                    gpu_size += offload_cache.element_size() * offload_cache.nelement()
                else:
                    cpu_size += offload_cache.element_size() * offload_cache.nelement()
                
    if hasattr(cache, 'offload_v_cache') and cache.offload_v_cache:
        for offload_cache in cache.offload_v_cache:
            if offload_cache is not None:
                if offload_cache.device.type == 'cuda':
                    gpu_size += offload_cache.element_size() * offload_cache.nelement()
                else:
                    cpu_size += offload_cache.element_size() * offload_cache.nelement()
    
    # 4. Block metadata and indices (usually GPU)
    metadata_attrs = ['block_meta', 'block_meta_idx', 'selection_cache']
    for attr_name in metadata_attrs:
        if hasattr(cache, attr_name):
            attr_list = getattr(cache, attr_name)
            if isinstance(attr_list, list):
                for item in attr_list:
                    if isinstance(item, torch.Tensor):
                        if item.device.type == 'cuda':
                            gpu_size += item.element_size() * item.nelement()
                        else:
                            cpu_size += item.element_size() * item.nelement()
    
    # 5. GPU buffers and temporary tensors
    gpu_tensor_attrs = ['temp_k', 'temp_v', 'gemm_o', 'softmax_o', 'norm', 'sum', 
                       'offsets', 'cnts', 'signals', 'gpu_base_offset']
    for attr_name in gpu_tensor_attrs:
        if hasattr(cache, attr_name):
            attr_value = getattr(cache, attr_name)
            if isinstance(attr_value, torch.Tensor):
                if attr_value.device.type == 'cuda':
                    gpu_size += attr_value.element_size() * attr_value.nelement()
                else:
                    cpu_size += attr_value.element_size() * attr_value.nelement()
            elif isinstance(attr_value, list):
                for item in attr_value:
                    if isinstance(item, torch.Tensor):
                        if item.device.type == 'cuda':
                            gpu_size += item.element_size() * item.nelement()
                        else:
                            cpu_size += item.element_size() * item.nelement()
    
    return {
        'total_size': gpu_size + cpu_size,
        'gpu_size': gpu_size, 
        'cpu_size': cpu_size
    }

def main(args: argparse.Namespace):
    if args.model_type == "qwen25-vl":
        pretrained = "Qwen/Qwen2.5-VL-7B-Instruct"
    elif args.model_type == "llava-ov":
        pretrained = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    else:
        raise NotImplementedError

    device_map = torch.device("cuda:0")
    model_kwargs = {
        "torch_dtype": "auto",
        "attn_implementation": "flash_attention_2",
        "device_map": device_map
    }
    llava_model_kwargs = {
        "revision": "main",
        "torch_dtype": "bfloat16",
        "device_map": device_map,
        "attn_implementation": "flash_attention_2",
        "trust_remote_code": False
    }
    warmup_iters = 0
    bench_iters = 2
    # non-full methods
    sparse_budget = 1024
    ratio = 0.1
    budget_ratio = 0.1
    os.environ["MODEL_TYPE"] = "qwen2.5_vl" if args.model_type == "qwen25-vl" else "llava_ov"
    os.environ["BUDGET_RATIO"] = str(budget_ratio)
    os.environ["BUDGET"] = str(sparse_budget)
    if args.method == "full":
        if args.model_type == "qwen25-vl":
            model = BaseModel.from_pretrained(pretrained, **model_kwargs).eval()
        elif args.model_type == "llava-ov":
            model = BaseLlavaModel.from_pretrained(pretrained, **llava_model_kwargs).eval()
    elif args.method == "hybridkv" or args.method == "hybridkv_cpu":
        os.environ["HEAD_CLASSIFY"] = str(args.head_classify)
        os.environ["BUDGET_METHOD"] = str(args.budget_method)
        if args.head_classify == "dynamic":
            os.environ["BUDGET_METHOD"] = "uniform"
        os.environ["RATIO"] = str(ratio)
        os.environ["METHOD"] = str(args.method)
        head_classify = os.environ["HEAD_CLASSIFY"]
        budget_method = os.environ["BUDGET_METHOD"]
        if args.model_type == "qwen25-vl":
            model = VidKOModel.from_pretrained(pretrained, **model_kwargs).eval()
        elif args.model_type == "llava-ov":
            model = HybridKVLlavaModel.from_pretrained(pretrained, **llava_model_kwargs).eval()
    else:
        os.environ["RATIO"] = str(ratio)
        os.environ["METHOD"] = str(args.method)
        if args.model_type == "qwen25-vl":
            replace_qwen(args.method)
            model = BaseModel.from_pretrained(pretrained, **model_kwargs).eval()
        elif args.model_type == "llava-ov":
            replace_llava_onevision(args.method)
            model = BaseLlavaModel.from_pretrained(pretrained, **llava_model_kwargs).eval()
    if args.model_type == "qwen25-vl":
        processor = AutoProcessor.from_pretrained(pretrained)
    elif args.model_type == "llava-ov":
        processor = AutoProcessor.from_pretrained(pretrained, revision="main", trust_remote_code=False)
        processor.tokenizer.padding_side = "left"

    num_samples = args.num_samples
    dataset_name = args.dataset_name
    if dataset_name == "videochatgpt":
        max_num_frames = 128
    else:
        max_num_frames = 256
    gen_max_token = 32
    batch_size = args.batch_size

    # Sample multimodal inputs based on dataset
    try:
        sampled_video_paths = sample_multimodal_inputs(dataset_name, num_samples)
        print(f"Sampled {len(sampled_video_paths)} video files from dataset '{dataset_name}'")
    except Exception as e:
        print(f"Error sampling inputs: {e}")
        # Fallback to default video
        sampled_video_paths = ["../assets/video.mp4"] * num_samples
        sample_questions = ["Describe this video in detail."] * num_samples
        print("Using fallback default video path")

    warmup_conversation = [
        {
            "role": "user",
            "content": [
                {"type": "video", "path": "../assets/video.mp4"},
                {"type": "text", "text": "Describe this video in detail."},
            ],
        }
    ]
    if args.model_type == "qwen25-vl":
        warmup_inputs = processor.apply_chat_template(
            warmup_conversation,
            video_fps=8,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device)

        for _ in range(warmup_iters):
            output = model.generate(
                **warmup_inputs,
                max_new_tokens=gen_max_token,
            )
            # Decode output to ensure the model is working
            generated_ids = [output[i][len(warmup_inputs.input_ids[i]):] for i in range(len(warmup_inputs.input_ids))]
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    print("Warmup Done...")

    # Set up log and output files
    if args.method != "full":
        if "hybridkv" in args.method:
            log_file = args.log_file if args.log_file else f"{args.model_type}_{args.method}_efficiency_{dataset_name}_{budget_ratio}_{head_classify}_{budget_method}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.log"
            output_file = args.output_file if args.output_file else f"{args.model_type}_{args.method}_efficiency_metric_{dataset_name}_{budget_ratio}_{head_classify}_{budget_method}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.json"
        else:
            log_file = args.log_file if args.log_file else f"{args.model_type}_{args.method}_efficiency_{dataset_name}_{budget_ratio}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.log"
            output_file = args.output_file if args.output_file else f"{args.model_type}_{args.method}_efficiency_metric_{dataset_name}_{budget_ratio}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.json"
    else:
        log_file = args.log_file if args.log_file else f"{args.model_type}_{args.method}_efficiency_{dataset_name}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.log"
        output_file = args.output_file if args.output_file else f"{args.model_type}_{args.method}_efficiency_metric_{dataset_name}_frame{max_num_frames}_batch_size{batch_size}_samples{num_samples}.json"
    os.remove(log_file) if os.path.exists(log_file) else None

    # Metrics to accumulate across all samples and iterations
    total_metrics = {
        "avg_seqlen": 0.0,
        "token_per_second": 0.0,
        "per_token_latency": 0.0,
        "peak_memory_gb": 0.0,
        "cache_size_gb": 0.0,
        "gpu_cache_size_gb": 0.0,
        "cpu_cache_size_gb": 0.0,
        "memory_without_cache_gb": 0.0
    }

    total_runs = num_samples * bench_iters

    # Run tests for each sample
    for sample_idx in range(num_samples):
        # Generate different input for each sample
        batched_messages = []
        context = USER_PROMPT[dataset_name]
        processed_visuals = []
        visual = sampled_video_paths[sample_idx]
        if args.model_type == "qwen25-vl":
            message = [{"role": "system", "content": SYSTEM_PROMPT[dataset_name]}]
            if isinstance(visual, str) and visual.endswith((".mp4", ".MP4", ".avi", ".mov", ".mkv")):  # Video file
                # print(f"Image/Video Path: {visual}")
                vr = decord.VideoReader(visual)
                first_frame = vr[0].asnumpy()
                height, width = first_frame.shape[:2]
                # max_pixels = height * width
                processed_visuals.append({"type": "video", "video": visual, "max_pixels": max_pixels, "min_pixels": min_pixels})
            elif isinstance(visual, Image.Image):  # Handle both single and multiple images
                base64_image = visual.convert("RGB")
                buffer = BytesIO()
                base64_image.save(buffer, format="JPEG")
                base64_bytes = base64.b64encode(buffer.getvalue())
                base64_string = base64_bytes.decode("utf-8")
                processed_visuals.append({"type": "image", "image": f"data:image/jpeg;base64,{base64_string}", "max_pixels": max_pixels, "min_pixels": min_pixels})

            message.append(
                {
                    "role": "user",
                    "content": processed_visuals + [{"type": "text", "text": context}],
                }
            )
            for _ in range(batch_size):
                batched_messages.append(message)
            texts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batched_messages]
            image_inputs, video_inputs = process_vision_info(batched_messages)
            if video_inputs is not None:
                for i in range(batch_size):
                    total_frames = video_inputs[i].shape[0]
                    indices = np.linspace(0, total_frames - 1, max_num_frames, dtype=int)
                    # Append the last frame index if not already included
                    if total_frames - 1 not in indices:
                        indices = np.append(indices, total_frames - 1)
                    video_inputs[i] = video_inputs[i][indices]
            inputs = processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        elif args.model_type == "llava-ov":
            if isinstance(visual, str) and visual.endswith((".mp4", ".MP4", ".avi", ".mov", ".mkv")):  # Video file
                task_type = "video"
                visuals = [visual]
            else:
                task_type = "image"
            if DEFAULT_IMAGE_TOKEN not in context:
                if task_type == "image":
                    image_tokens = [DEFAULT_IMAGE_TOKEN] * len(visuals)
                elif task_type == "video":
                    image_tokens = [DEFAULT_VIDEO_TOKEN] * len(visuals)
                image_tokens = " ".join(image_tokens)
                context = f"{image_tokens}\n{context}"
            # Apply chat template
            message = [{"role": "user", "content": context}]
            if processor.tokenizer.chat_template is not None:
                text = processor.tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            else:
                processor.tokenizer.chat_template = VICUNA_CHAT_TEMPLATE
                text = processor.tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            visuals = [load_video(visuals, max_num_frames)]
            inputs = processor(videos=visuals, text=text, return_tensors="pt").to(model.device, model.dtype)
        else:
            raise NotImplementedError
        inputs = inputs.to(model.device)

        # inputs = processor.apply_chat_template(
        #     conversation,
        #     video_fps=8,
        #     add_generation_prompt=True,
        #     tokenize=True,
        #     return_dict=True,
        #     return_tensors="pt"
        # ).to(model.device)

        seqlen = inputs.input_ids.shape[1]
        print(f"===== Processing Sample {sample_idx + 1}/{num_samples} (seqlen: {seqlen}) =====")

        # Log sample header with input details
        with open(log_file, "a") as f:
            f.write(f"===== Sample {sample_idx + 1}/{num_samples} (seqlen: {seqlen}) =====\n")

        for iter_idx in range(bench_iters):
            print(f"--------- Sample {sample_idx + 1}, Iteration {iter_idx + 1}, Input sequence length: {seqlen}")

            # Reset memory stats for this iteration
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            # Test 1: TTFT (Time to First Token)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            output = model.generate(
                **inputs,
                use_cache=True,
                max_new_tokens=1,
            )
            torch.cuda.synchronize()
            end = time.perf_counter()
            ttft = end - begin
            print(f"First token: {output[0][-1]} \r")

            torch.cuda.synchronize()
            time.sleep(5)

            # Test 2: TT2T (Time to Second Token)
            begin = time.perf_counter()
            output = model.generate(
                **inputs,
                use_cache=True,
                max_new_tokens=2,
            )
            torch.cuda.synchronize()
            end = time.perf_counter()
            tt2t = end - begin
            print(f"Second token: {output[0][-1]} \r")

            torch.cuda.synchronize()
            time.sleep(2)

            # Test 3: Full generation with memory tracking
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            output = model.generate(
                **inputs,
                max_new_tokens=gen_max_token,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_attentions=False,
            )

            torch.cuda.synchronize()
            end = time.perf_counter()
            peak_memory = torch.cuda.max_memory_allocated()

            # Calculate cache size if possible
            cache_size = 0
            gpu_cache_size = 0
            cpu_cache_size = 0

            if hasattr(output, 'past_key_values') and output.past_key_values is not None:
                if isinstance(output.past_key_values, (HybridKVCache, HybridKVCache_CPU)):
                    cache_breakdown = get_hybridkv_cache_size_detailed(output.past_key_values)
                    cache_size = cache_breakdown['total_size']
                    gpu_cache_size = cache_breakdown['gpu_size']
                    cpu_cache_size = cache_breakdown['cpu_size']
                else:
                    cache_size = get_size_of_cache(output.past_key_values)
                    gpu_cache_size = cache_size  # For non-HybridKV, assume all GPU
                    cpu_cache_size = 0

            time.sleep(2)
            decoding_elapsed = end - begin - tt2t

            # Decode output for verification
            generated_ids = [output.sequences[i][len(inputs.input_ids[i]):] for i in range(len(inputs.input_ids))]
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            print(f"Generated text preview: {output_text}...")
            gen_len = len(generated_ids[0])

            # Calculate memory metrics
            peak_memory_gb = peak_memory / 1024**3
            cache_size_gb = cache_size / 1024**3
            gpu_cache_size_gb = gpu_cache_size / 1024**3
            cpu_cache_size_gb = cpu_cache_size / 1024**3
            memory_without_cache_gb = (peak_memory - gpu_cache_size) / 1024**3  # Only subtract GPU cache from peak memory

            token_per_second = batch_size * (gen_len - 2) / decoding_elapsed if gen_len > 2 else 0
            per_token_latency = (decoding_elapsed) / batch_size / (gen_len - 2) * 1e3 if gen_len > 2 else 0
            result_msg = f"Sample {sample_idx + 1}, Iteration {iter_idx + 1} results:\n" \
                         f"Input len: {seqlen}, gen seq_len: {gen_len},\n" \
                         f"TTFT: {ttft:.4f}s, TT2T: {tt2t:.4f}s, " \
                         f"Decoding elapsed: {decoding_elapsed:.4f}s, " \
                         f"Per decoding token: {per_token_latency:.4f}ms, " \
                         f"Token per second: {token_per_second:.4f} tokens/s\n" \
                         f"Peak memory: {peak_memory_gb:.4f} GB, " \
                         f"Total cache size: {cache_size_gb:.4f} GB, " \
                         f"GPU cache size: {gpu_cache_size_gb:.4f} GB, " \
                         f"CPU cache size: {cpu_cache_size_gb:.4f} GB, " \
                         f"Memory w/o GPU cache: {memory_without_cache_gb:.4f} GB"

            with open(log_file, "a") as f:
                f.write(result_msg + "\n")

            # Accumulate metrics
            total_metrics["avg_seqlen"] += seqlen
            total_metrics["token_per_second"] += token_per_second
            total_metrics["per_token_latency"] += per_token_latency
            total_metrics["peak_memory_gb"] += peak_memory_gb
            total_metrics["cache_size_gb"] += cache_size_gb
            total_metrics["gpu_cache_size_gb"] += gpu_cache_size_gb
            total_metrics["cpu_cache_size_gb"] += cpu_cache_size_gb
            total_metrics["memory_without_cache_gb"] += memory_without_cache_gb

            print(f"Sample {sample_idx + 1}, Iter {iter_idx + 1}: Input len: {seqlen}, gen seq_len: {gen_len}, "
                    f"ttft: {ttft:.4f}s, "
                    f"tt2t: {tt2t:.4f}s, "
                    f"decoding elapsed: {decoding_elapsed:.4f}s, "
                    f"per decoding token: {per_token_latency:.4f}ms"
                    f", token per second: {token_per_second:.4f} tokens/s"
                    f", peak memory: {peak_memory_gb:.4f} GB"
                    f", total cache: {cache_size_gb:.4f} GB"
                    f", GPU cache: {gpu_cache_size_gb:.4f} GB"
                    f", CPU cache: {cpu_cache_size_gb:.4f} GB\n")

            # Clear GPU cache
            torch.cuda.empty_cache()

    # Calculate average metrics across all samples and iterations
    avg_metrics = {}
    for metric in total_metrics:
        avg_metrics[metric] = round(total_metrics[metric] / total_runs, 4)

    print(f"\n===== Average metrics across {num_samples} samples and {bench_iters} iterations per sample =====")
    print(f"  Average Sequence Length: {avg_metrics["avg_seqlen"]}")
    print(f"  Per token latency: {avg_metrics["per_token_latency"]} ms")
    print(f"  Token per second: {avg_metrics['token_per_second']:.4f} tokens/s")
    print(f"  Peak memory: {avg_metrics['peak_memory_gb']:.4f} GB")
    print(f"  Total cache size: {avg_metrics['cache_size_gb']:.4f} GB")
    print(f"  GPU cache size: {avg_metrics['gpu_cache_size_gb']:.4f} GB")
    print(f"  CPU cache size: {avg_metrics['cpu_cache_size_gb']:.4f} GB")
    print(f"  Memory w/o GPU cache: {avg_metrics['memory_without_cache_gb']:.4f} GB")

    # Add summary information to the metrics
    avg_metrics["num_samples"] = num_samples
    avg_metrics["bench_iters"] = bench_iters
    avg_metrics["total_runs"] = total_runs

    with open(log_file, "a") as f:
        f.write(f"\n===== FINAL AVERAGES =====\n")
        f.write(f"Average across {num_samples} samples and {bench_iters} iterations per sample:\n")
        for key, value in avg_metrics.items():
            if key not in ["num_samples", "bench_iters", "total_runs"]:
                f.write(f"  {key}: {value}\n")

    with open(output_file, "w") as f:
        json.dump(avg_metrics, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run efficiency tests.")
    parser.add_argument("--method", type=str, default="hybridkv_cpu",
                         choices=["full", "hybridkv", "hybridkv_cpu", "sparsemm", "snapkv", "madakv", "lookm"],
                         help="Method to run the efficiency test.")
    parser.add_argument("--head_classify", type=str, default="head_ada", help="Head Classification Method for HybridKV")
    parser.add_argument("--budget_method", type=str, default="head_ada", help="Budget Allocation Method for HybridKV")
    parser.add_argument("--log_file", type=str, default=None, required=False)
    parser.add_argument("--output_file", type=str, default=None, required=False)
    parser.add_argument("--num_samples", type=int, default=20, help="Number of input samples to test")
    parser.add_argument("--dataset_name", type=str, default="videochatgpt", help="Dataset name to sample from")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for efficiency evaluation")
    parser.add_argument("--model_type", type=str, default="qwen25-vl", choices=["qwen25-vl", "llava-ov"], help="Model type to evaluate")
    args = parser.parse_args()
    main(args)