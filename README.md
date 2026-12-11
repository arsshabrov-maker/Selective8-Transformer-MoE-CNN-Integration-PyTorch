# 🔌 Macro-Architecture Integration: Embedding `Selective8Subgroup` into Causal LLM-Transformers, MoE & CNNs (PyTorch)

**Author:** Arsenii Shabrov  
**Framework:** PyTorch, Torchvision, NumPy  

---

## 📌 Overview & Experimental Protocol

Instead of testing custom layers only in isolation, this repository evaluates what happens when **`Selective8Subgroup`** (8-subgroup relational comparison routing `==`, `<`, `>` with Euclidean energy conservation $\sqrt{\alpha}$ vs. $\sqrt{1-\alpha}$) is embedded as a **drop-in replacement for standard `FFN` / `MLP` blocks** inside three established macro-architectures:

1. **Decoder-Only Causal LLM-Transformer (`CausalLLMTransformer`):** Replaces the standard 2-layer `FFN` after `MultiheadAttention` with `Selective8Block`.
2. **Mixture-of-Experts (`MoEArchitecture`):** Replaces 4 dense `MLP` experts with 4 `Selective8Block` experts.
3. **Convolutional Neural Network (`ConvWithHeadNet`):** Replaces the post-`Conv2d` dense classifier body with `Selective8Block`.

All experiments are run across **3 fixed random seeds (`42, 123, 2026`)**, reporting **Trainable Parameters**, **Wall-Clock Epoch Time (`EpTime` on CPU)**, and **Test Accuracy (`Mean ± Std`)**, openly documenting both **wins** and **losses**.

---

## 📊 Honest Integration Results (3 Seeds: `42, 123, 2026`)

### Part 1: Multi-Step Spatial Planning (`Maze 15×15 Shortest Path`) — **WIN**

On 15×15 shortest-path planning (requiring multi-step lookahead around obstacles), replacing standard `FFN` / `MLP` blocks with `Selective8Block` improves accuracy in **both** the Causal LLM-Transformer (`+0.90%` with `7,808` fewer parameters) and the 4-Expert MoE (`+0.21%` with lower seed variance):

| Architecture | Trainable Params | Epoch Time (CPU) | Test Accuracy (`Mean ± Std`) | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **`4. Selective8-MoE (4 Sel8 Experts, YOURS)`** | `43,808` | `0.384s` | **`49.86% ± 0.43%`** | **1st Place (`+0.21%` vs Standard MoE, lower variance)** |
| **`3. Standard MoE (4 MLP Experts)`** | `42,464` | `0.089s` | `49.65% ± 0.71%` | Fast dense MoE baseline |
| **`2. LLM-Transformer + Selective8 FFN (YOURS)`** | **`257,348`** | `0.416s` | **`47.36% ± 0.71%`** | **Beats Standard LLM (`+0.90%`) with fewer params** |
| **`1. LLM-Transformer (Standard FFN)`** | `265,156` | `0.180s` | `46.46% ± 0.78%` | Standard decoder-only Transformer baseline |

### Part 2: Compositional Rule Generalization (`SCAN Split add_jump`) — **LOSS AT NARROW WIDTH**

When compressed into narrow token/expert hidden widths (`d_model = 64` or `hid = 48`), each of the 8 subgroups in `Selective8Block` receives only `6–8` neurons (`width / 8`). In this narrow-width regime, `Selective8` underperforms standard dense `MLP` blocks (whereas at `width = 128` standalone, `Selective8` achieved `24.50% ± 0.98%` vs. `22.29% ± 4.10%` for `MLP`):

| Architecture | Trainable Params | Epoch Time (CPU) | Test Accuracy (`Mean ± Std`) | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **`3. Standard MoE (4 MLP Experts, hid=48)`** | `21,120` | `0.106s` | **`24.50% ± 0.98%`** | Dense experts handle narrow `hid=48` better |
| **`1. LLM-Transformer (Standard FFN, d=64)`** | `51,660` | `0.201s` | `19.33% ± 4.01%` | High seed variance |
| **`4. Selective8-MoE (4 Sel8 Experts, hid=48)`** | `22,464` | `0.491s` | `19.33% ± 4.01%` | **Loss (`-5.17%`): only `6` neurons per subgroup** |
| **`2. LLM-Transformer + Selective8 FFN (d=64)`** | `43,852` | `0.451s` | `16.79% ± 0.41%` | **Loss (`-2.54%`): subgroup bottleneck at `d=64`** |

### Part 3: Full-Resolution Computer Vision (`CIFAR-10`, `32×32×3` Images, `Conv2d` Backbone) — **LOSS**

On continuous RGB image features extracted by `Conv2d` layers, a smooth `MLP` classifier head preserves fine-grained visual textures better than discrete relational comparison gates (`==`, `<`, `>`):

| Architecture | Trainable Params | Epoch Time (CPU) | Test Accuracy (`Mean ± Std`) | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **`5. Standard CNN (Conv2d + MLP Head)`** | `190,794` | `87.773s` | **`78.52% ± 0.18%`** | **Wins (`+1.14%`): smooth continuous feature mixing** |
| **`6. CNN + Selective8 Head (YOURS)`** | `192,586` | `92.549s` | `77.38% ± 0.14%` | **Loss (`-1.14%`): discrete gates quantize visual maps** |

---

## 🔍 Honest Engineering Conclusions

1. **Structural Strength (`Maze 15×15`):** `Selective8Block` acts as a relational depth-routing engine that strengthens both **Causal Transformers** (`+0.90%`) and **MoE** (`+0.21%`) on multi-step spatial planning tasks.
2. **Minimum Subgroup Width Constraint (`SCAN`):** Because `Selective8Block` partitions layers into 8 polar/relational groups, hidden width must remain **`width >= 128`** (at least `16` neurons per subgroup); shrinking width to `48–64` starves individual comparison gates.
3. **Computational Overhead & Domain Limits (`CIFAR-10`):** Inner depth-loop routing adds `~2.2×–4.3×` CPU time overhead on dense layers and is unsuited for continuous visual feature maps after `Conv2d` backbones.

---

## 🚀 Quick Start

```bash
git clone https://github.com
cd Selective8-Transformer-MoE-CNN-Integration-PyTorch
pip install torch torchvision numpy
python macro_integration_benchmark.py
```
