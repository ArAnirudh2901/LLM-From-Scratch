# LLM from Scratch 🚀

A modular, clean, and educational implementation of modern Large Language Model (LLM) components and training pipelines built from scratch in PyTorch.

---

## 📐 Architecture Overview

![Part 1: Building Transformer Architecture](Architecture/Part_1_Building_Transformer_Arch.jpg)

![Part 2: Training Tiny LLM](Architecture/Part_2_Training_LLM.jpg)

---

## 📁 Repository Layout

```text
LLM_from_Scratch/
├── 1_Transformer_arch/            # Part 1: Core Attention & Transformer Architecture
│   ├── single_head.py             # Single-Head Self-Attention module
│   ├── multi_head.py              # Multi-Head Self-Attention (MHSA) module
│   ├── attn_mask.py               # Causal attention masking helpers
│   ├── pos_encoding.py            # Sinusoidal Positional Encoding
│   ├── attn_numpy_demo.py         # Numpy baseline demonstration
│   ├── demo_mha_shapes.py         # Tensor shape walkthroughs for MHSA
│   ├── demo_visualize_multi_head.py# Attention heatmaps & visualizer
│   ├── test_attn_math.py          # Pytest mathematical sanity checks
│   ├── test_causal_mask.py        # Pytest causal masking tests
│   ├── vis_utils.py               # Visualization helper utilities
│   └── orchestrator.py            # Master test runner & visualization suite
│
├── 2_Training_Tiny_LLM/           # Part 2: Training & Generation Pipeline + the Kinthread kinship model
│   ├── orchestrator.py            # Runs quick smoke-train, eval & sampling of the base 13M GPT
│   ├── model_gpt.py, train.py     # The base GPT and its training loop
│   ├── model_reader.py, reader.py # v10 reader (39.5M) and its grammar-constrained beam search
│   ├── train_reader.py            # Trains the reader
│   ├── kinlogic/                  # Exact family logic: prepare, rule readers, fact language, engine, exam layer
│   ├── eval/                      # Real-question scoring, locked test, gauntlet, consistency
│   └── web/                       # C engines compiled to WebAssembly for the browser
│
├── Architecture/                  # System architecture diagrams & reference visuals
│   ├── Part_1_Building_Transformer_Arch.jpg
│   └── Part_2_Training_LLM.jpg
│
├── .gitignore                     # Git ignore rules for Python, PyTorch & OS artifacts
└── requirements.txt               # Required Python dependencies
```

---

## 🧬 Part 2 result: Kinthread

`2_Training_Tiny_LLM/` grows the tiny GPT into the model behind **[Kinthread](https://kinthread.pages.dev)**, a website
that solves blood-relation questions step by step in the browser. Everything is trained from scratch here.

- **How it answers:** rules turn people into placeholders (`@0`, `@1`, …). The **v10 reader** writes the family facts
  the text states (`@1 mother #1 ; #1 brother #2 ; ask @1 #2`), with a grammar-checked beam search. An exact engine
  (`kinlogic/`) builds every family that fits and works out the relation. The readings then vote on the answer.
- **Selected model: v10-r15** (deployed 2026-11-03). 16 layers, 6 heads, width 384; RoPE, RMSNorm with QK-norm,
  SwiGLU, tied embeddings, pointer-copy head, prefix-LM; 39.5M exact fp32 parameters (never quantized).
- **Results on real exam questions** (evaluation only, never trained on): dev 74.5% fair / 78.2% verified; locked
  test, scored once, 69.2% fair / 73.3% verified. The 85% target is not met yet.
- Checkpoints, data and the browser export live in
  [Kinthread-llm-model](https://github.com/ArAnirudh2901/Kinthread-llm-model), a copy of this folder with its history.
  Its README explains the model in full; `2_Training_Tiny_LLM/JOURNEY.md` tells the story.

---

## ⚡ Quickstart & Setup

### 1. Prerequisites & Installation

Clone the repository and install the dependencies:

```bash
git clone <your-repo-url>
cd LLM_from_Scratch

# Create and activate a virtual environment (optional but recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

---

## 🧪 Running Tests & Visualizations

To run the complete test suite, shape walkthroughs, and visualization visual generators for **Part 1 (Transformer Architecture)**:

```bash
cd 1_Transformer_arch
python orchestrator.py --visualize
```

This will:
- Execute `numpy` baseline attention calculations.
- Run unit test assertions via `pytest`.
- Print step-by-step tensor shape transformations for Multi-Head Attention.
- Generate attention heatmaps and save PNG diagrams to `./out/`.

---

## 📋 Requirements

- `torch >= 2.0.0`
- `numpy >= 1.24.0`
- `matplotlib >= 3.7.0`
- `pytest >= 7.0.0`

---

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
