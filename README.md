<div align=center>

<h1> 🧷 Variation-aware Vision Token Dropping for Faster Large Vision-Language Models 🚀 </h1>

<h4 align="center"> 

[Junjie Chen](https://github.com/xuyang-liu16)<sup>1*</sup>,
[Xuyang Liu](https://xuyang-liu16.github.io/)<sup>1*,†</sup>,
[Zichen Wen](https://scholar.google.com/citations?hl=en&user=N-aPFvEAAAAJ)<sup>2</sup>,
[Yiyu Wang]()<sup>2</sup>,
[Siteng Huang](https://kyonhuang.top/)<sup>3</sup>,
[Honggang Chen](https://sites.google.com/view/honggangchen/)<sup>1✉</sup>

<sup>1</sup>Sichuan University, <sup>2</sup>EPIC Lab, Shanghai Jiao Tong University, <sup>3</sup>Zhejiang University

</h4>

<p>
  <a href="https://arxiv.org/abs/2509.01552"><img src="https://img.shields.io/badge/📄_Paper-arXiv_2509.01552-blue"></a>
  <a href="https://github.com/xuyang-liu16/V2Drop"><img src="https://img.shields.io/badge/📂_Code-GitHub-black"></a>
  <img src="https://img.shields.io/badge/🏆_Venue-CVPR_2026-green">
</p>

</div>

## 🔥 News

* **`2026.03.15`** 💻 Our [Code](https://github.com/xuyang-liu16/V2Drop/tree/main/Qwen2-VL) of Qwen2-VL is available! This work also references [DRAT](https://github.com/ZichenWen1/DART/tree/main/Qwen2-VL), thanks for their contributions.
* **`2026.02.21`** 🎊 Our [V<sup>2</sup>Drop](https://arxiv.org/abs/2509.01552) has been accepted by **CVPR 2026**! 
* **`2025.08.27`** 🤗 We release our latest work [V<sup>2</sup>Drop](https://arxiv.org/abs/2509.01552), a variation-aware vision token dropping method for plug-and-play inference LVLM acceleration.

<p align="center"> <img src="images/motivation.png" width="1000" align="center"> </p>

> **TLDR:** Token-wise variation intuitively reflects vision token importance (green boxes) while maintaining compatibility with efficient operators. Thus, we present V<sup>2</sup>Drop, a plug-and-play framework that measures token-wise variation across adjacent LLM layers and progressively drops vision tokens with minimal variation, thereby achieving plug-and-play inference acceleration.

---

## 📁 Project Structure

```
V2Drop/
├── README.md                 # Project documentation
├── LICENSE                   # Apache 2.0 License
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Package config (LLaVA-based)
├── predict.py                # Replicate deployment predictor
├── cog.yaml                  # Replicate cog config
│
├── llava/                    # Core LLaVA model code
│   ├── model/
│   │   └── language_model/
│   │       └── V2Drop.py     # 🔑 Core V2Drop implementation
│   ├── eval/                 # Evaluation scripts
│   └── train/                # Training scripts
│
├── Qwen2-VL/                 # Qwen2-VL variant with V2Drop
├── scripts/                  # Training & evaluation shell scripts
├── images/                   # Paper figures
├── playground/               # Playground data
│
├── experiments/              # Reproduction experiments
│   ├── download_model.py     # Download LLaVA-1.5-7B weights
│   ├── download_dataset.py   # Download ActivityNet-QA dataset
│   ├── test_model.py         # Verify model loading
│   ├── run_experiment.py     # Baseline accuracy & speed test
│   ├── run_v2drop.py         # V2Drop speed vs drop ratio
│   ├── run_v2drop_multi.py   # Multi-image V2Drop test
│   ├── run_video.py          # Real video frame QA test
│   └── plot_results.py       # Generate result charts
│
└── results/                  # Experiment outputs
    ├── v2drop_results.png    # Result chart v1
    └── v2drop_results_v2.png # Result chart v2 (latest)
```

---

## 🛠 Setup

### 1. Clone & Environment

```bash
git clone https://github.com/xuyang-liu16/V2Drop
cd V2Drop

conda create -n V2Drop python=3.10 -y
conda activate V2Drop
pip install -r requirements.txt
pip install -e .
pip install flash-attn --no-build-isolation
```

### 2. Download Model & Dataset

```bash
# Download LLaVA-1.5-7B (~13GB)
python experiments/download_model.py

# Download ActivityNet-QA dataset
python experiments/download_dataset.py

# Verify model loads correctly
python experiments/test_model.py
```

> For users with limited access to Hugging Face (e.g., from mainland China):
> ```bash
> pip install -U huggingface_hub hf_transfer -i https://mirrors.aliyun.com/pypi/simple/
> export HF_ENDPOINT=https://hf-mirror.com
> huggingface-cli download --resume-download liuhaotian/llava-v1.5-7b --local-dir ./models/llava-v1.5-7b
> ```

---

## 🧪 Experiments

All experiment scripts are in the `experiments/` directory. Run them from the project root:

```bash
# Baseline: accuracy + inference time on ActivityNet-QA
python experiments/run_experiment.py

# V2Drop speed test across different drop ratios
python experiments/run_v2drop.py

# Multi-image V2Drop test (different synthetic images per sample)
python experiments/run_v2drop_multi.py

# Real video frame QA test
python experiments/run_video.py

# Generate result charts
python experiments/plot_results.py
```

---

## 📊 Results

Tested on **RTX 4060 (8GB)** with 4-bit quantization.

| Drop Ratio | Image QA Speedup | Video QA Speedup |
|:----------:|:----------------:|:----------------:|
| 0% (baseline) | 1.00× | 1.00× |
| 25% | 1.05× | 1.16× |
| 50% | 1.01× | 1.19× |
| 75% | 1.05× | **1.20×** |

**Key findings:**
- Real video frames have higher token redundancy → better speedup than synthetic images
- Speedup on 8GB consumer GPU approaches the paper's reported 1.30× (tested on high-end GPUs)
- Simple/synthetic images show limited speedup due to low token redundancy
- 4-bit quantization limits the acceleration headroom

### Charts

![Results v2](results/v2drop_results_v2.png)

---

## 🚀 Evaluation (Paper Benchmarks)

Example for evaluating TextVQA:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/textvqa.sh
```

Example for evaluating MME:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/mme.sh
```

Please follow [LLaVA-Evaluation](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) for full benchmark setup.

---

## 💥 Core Implementation

The core V2Drop logic is in [`llava/model/language_model/V2Drop.py`](llava/model/language_model/V2Drop.py). It measures token-wise variation across adjacent LLM layers and progressively drops vision tokens with minimal variation — enabling plug-and-play inference acceleration without retraining.

---

## 📌 Citation

Please consider citing our paper if our work helps your research.

```bibtex
@misc{chen2025variationawarevisiontokendropping,
      title={Variation-aware Vision Token Dropping for Faster Large Vision-Language Models}, 
      author={Junjie Chen and Xuyang Liu and Zichen Wen and Yiyu Wang and Siteng Huang and Honggang Chen},
      year={2025},
      eprint={2509.01552},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.01552}, 
}
```

---

## 📄 License

This project is released under the [Apache 2.0 License](LICENSE).
