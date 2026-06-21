# HybridKV: Hybrid KV Cache Compression for Efficient Multimodal Large Language Model Inference

## Introduction

Multimodal Large Language Models (MLLMs) have advanced unified reasoning over text, images, and videos, but their inference is hindered by the rapid growth of key–value (KV) caches. Each visual input expands into thousands of tokens, causing caches to scale linearly with context length and remain resident in GPU memory throughout decoding, which leads to prohibitive memory overhead and latency even on high-end GPUs. A common solution is to compress caches under a fixed allocated budget at different granularities: token-level uniformly discards less important tokens, layer-level varies retention across layers, and head-level redistributes budgets across heads. Yet these approaches stop at allocation and overlook the heterogeneous behaviors of attention heads that require distinct compression strategies. We propose HybridKV, a hybrid KV cache compression framework that integrates complementary strategies in three stages: heads are first classified into static or dynamic types using text-centric attention; then a top-down budget allocation scheme hierarchically assigns KV budgets; finally, static heads are compressed by text-prior pruning and dynamic heads by chunk-wise retrieval. Experiments on 11 multimodal benchmarks with Qwen2.5-VL-7B show that HybridKV reduces KV cache memory and achieves faster decoding, with almost no performance drop or even higher relative to the full-cache MLLM.

## Installation
1. Clone this repository:
```bash
git clone https://github.com/KevinZeng08/hybrid-kv.git
cd hybrid-kv
git submodule update --init --recursive 
```

2. Init your environment
```bash
conda create -n hybridkv python=3.12 -y
conda activate hybridkv
```

3. Install packages
```bash
pip install -e .
pip install flash-attn==2.7.4.post1 --no-build-isolation # currently only support FlashAttention
pip install qwen-vl-utils
```

```bash
pip uninstall ninja && pip cache purge && pip install ninja --no-cache-dir
cd csrc && make
cd ..
```

4. Install lmms-eval for evaluation
```bash
cd lmms-eval
pip install -e .
cd ..
# for NextQA
pip install pywsd
python -c "          
import nltk
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')
"
```

## Experiments
### Accuracy on Image Tasks
```bash
cd hybridkv
bash eval_mile_hybridkv.sh
```

### Accuracy on Video Tasks
```bash
cd scripts
bash eval/qwen_ratio_hybridkv.sh
```

### Efficiency
```bash
cd hybridkv
python efficiency.py
```



## Acknowledgement

- We appreciate to [SparseMM](https://github.com/CR400AF-A/SparseMM), [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and [ShadowKV](https://github.com/ByteDance-Seed/ShadowKV) for their contributions of open-source code, which have significantly facilitated the advancement of this project.

## Citation

If you find our work useful or relevant to your research, please kindly cite our paper:

```bibtex
@article{zeng2026hybridkv,
  title={Hybridkv: Hybrid kv cache compression for efficient multimodal large language model inference},
  author={Zeng, Bowen and Ren, Feiyang and Zhang, Jun and Gu, Xiaoling and Chen, Ke and Shou, Lidan and Li, Huan},
  journal={arXiv preprint arXiv:2604.05887},
  year={2026}
}
```