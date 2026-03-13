# Architecture Reference

Complete layer-by-layer breakdown and data flow for every model in this project.

---

## Table of Contents

|  | Notebook | Dataset | Type | Precision |
|---|----------|---------|------|-----------|
| 1 | [FP32_mnist.ipynb](#1-fp32-baseline--mnist) | MNIST | SimpleCNN (4 layers) | FP32 |
| 2 | [admm_cnn_mnist.ipynb](#2-admm-ternary--mnist) | MNIST | SimpleCNN (4 layers) | Ternary (2-bit) |
| 3 | [FP32_cifar10.ipynb](#3-fp32-baseline--cifar-10) | CIFAR-10 | CIFAR_CNN (5 layers) | FP32 |
| 4 | [admm_cnn_cifar10.ipynb](#4-admm-binary--cifar-10-from-scratch) | CIFAR-10 | CIFAR_CNN (5 layers) | Binary (1-bit) |
| 5 | [admm_cnn_pretrained_cifar10.ipynb](#5-admm-binary--cifar-10-pretrained) | CIFAR-10 | CIFAR_CNN (5 layers) | Binary (1-bit) |

---


## 1. FP32 Baseline — MNIST

**File:** `FP32_mnist.ipynb` &nbsp;|&nbsp; **Model:** `SimpleCNN` &nbsp;|&nbsp; **Dataset:** MNIST (28×28 grayscale, 10 classes)

**Precision:** FP32 &nbsp;|&nbsp; **Optimizer:** Adam (lr=1e-3) &nbsp;|&nbsp; **Epochs:** 5 &nbsp;|&nbsp; **Accuracy:** 98.93% &nbsp;|&nbsp; **Time:** ~352s (GPU)

---

### Architecture Flowchart

```mermaid
flowchart TD
    A["🖼️ Input
    1 × 28 × 28 — grayscale"]

    B["Conv2d — 1 → 32 filters, 3×3, pad=1
    288 weights + 32 biases = 320 params
    Output: 32 × 28 × 28"]

    C["ReLU
    zero out negatives"]

    D["MaxPool2d 2×2
    Output: 32 × 14 × 14"]

    E["Conv2d — 32 → 64 filters, 3×3, pad=1
    18,432 weights + 64 biases = 18,496 params
    Output: 64 × 14 × 14"]

    F["ReLU"]

    G["MaxPool2d 2×2
    Output: 64 × 7 × 7"]

    H["Flatten
    64 × 7 × 7 = 3,136 values"]

    I["Linear — 3,136 → 128
    401,408 weights + 128 biases = 401,536 params"]

    J["ReLU"]

    K["Linear — 128 → 10
    1,280 weights + 10 biases = 1,290 params"]

    L[" Output — 10 class scores
    argmax → predicted digit"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#CECBF6,stroke:#534AB7,color:#26215C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#CECBF6,stroke:#534AB7,color:#26215C
    style F fill:#CECBF6,stroke:#534AB7,color:#26215C
    style G fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style H fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style I fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style J fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style K fill:#FAC775,stroke:#854F0B,color:#412402
    style L fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Parameter Table

| Layer | Output Shape | Weights | Biases | Params | Memory (FP32) |
|-------|-------------|---------|--------|--------|---------------|
| Input | 1 × 28 × 28 | — | — | — | 3,136 B |
| Conv1 + ReLU | 32 × 28 × 28 | 288 | 32 | 320 | 1,280 B |
| MaxPool1 | 32 × 14 × 14 | — | — | — | — |
| Conv2 + ReLU | 64 × 14 × 14 | 18,432 | 64 | 18,496 | 73,984 B |
| MaxPool2 | 64 × 7 × 7 | — | — | — | — |
| Flatten | 3,136 | — | — | — | — |
| FC1 + ReLU | 128 | 401,408 | 128 | 401,536 | 1,606,144 B |
| FC2 | 10 | 1,280 | 10 | 1,290 | 5,160 B |
| **Total** | | **421,408** | **234** | **421,642** | **≈ 1.68 MB** |

---

## 2. ADMM Ternary — MNIST

**File:** `admm_cnn_mnist.ipynb` &nbsp;|&nbsp; **Model:** `MNIST_CNN` (same architecture as FP32)

**Precision:** Ternary $\{-\alpha, 0, +\alpha\}$ &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 98.92% &nbsp;|&nbsp; **Deployed size:** 422 KB

> The neural network architecture is **identical** to Section 1. What changes is how weights are trained and stored.

---

### ADMM Training Loop

```mermaid
flowchart TD
    A["Initialize
    W ← pretrained FP32 weights
    G ← copy of W  |  λ ← zeros"]

    B["W-step — Continuous Optimization
    loss = CrossEntropy + ρ/2 × ‖W − G + λ‖²
    Backpropagate and update W via Adam"]

    C["G-step — Ternary Projection
    V = W + λ
    α = (V·Q) / (Q·Q)
    Q = Π{−1, 0, +1}(V / α)
    G = α × Q"]

    D["λ-step — Dual Update
    λ = λ + (W − G)
    accumulates the constraint gap"]

    E{"‖W − G‖ small enough?"}

    F["Extract final ternary weights
    Store: int8 Q + float32 α per layer
    Final model ≈ 422 KB"]

    A --> B --> C --> D --> E
    E -- No --> B
    E -- Yes --> F

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style C fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#FAC775,stroke:#854F0B,color:#412402
    style F fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### ADMM Variable Roles

| Variable | Type | Role |
|----------|------|------|
| $W$ — continuous | FP32 | Trainable weights, updated via backprop |
| $G$ — quantized target | Ternary (`int8`) | Discrete approximation — what $W$ should become |
| $\lambda$ — dual | FP32 | Tracks accumulated error between $W$ and $G$, enforces $W = G$ |

---

### Inference Flowchart (After Quantization)

```mermaid
flowchart LR
    A["Input
    1 × 28 × 28"]
    B["Conv1
    W = α₁ × Q₁"]
    C["ReLU → MaxPool"]
    D["Conv2
    W = α₂ × Q₂"]
    E["ReLU → MaxPool"]
    F["Flatten"]
    G["FC1
    W = α₃ × Q₃"]
    H["ReLU"]
    I["FC2
    W = α₄ × Q₄"]
    J["Output
    10 scores"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style D fill:#CECBF6,stroke:#534AB7,color:#26215C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style G fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style H fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style I fill:#FAC775,stroke:#854F0B,color:#412402
    style J fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Quantized Storage Table

Each weight stored as `int8` (1 byte) instead of `float32` (4 bytes), plus one `float32` scale $\alpha$ per layer.

| Layer | Weights (int8) | Biases (FP32) | α (FP32) | Total |
|-------|---------------|--------------|----------|-------|
| Conv1 | 288 B | 128 B | 4 B | 420 B |
| Conv2 | 18,432 B | 256 B | 4 B | 18,692 B |
| FC1 | 401,408 B | 512 B | 4 B | 401,924 B |
| FC2 | 1,280 B | 40 B | 4 B | 1,324 B |
| **Total** | | | | **≈ 422 KB** |

> **4× compression: 1.68 MB → 422 KB with only 0.14% accuracy drop.**

---

## 3. FP32 Baseline — CIFAR-10

**File:** `FP32_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` &nbsp;|&nbsp; **Dataset:** CIFAR-10 (32×32 RGB, 10 classes)

**Precision:** FP32 &nbsp;|&nbsp; **Optimizer:** Adam (lr=1e-3) &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 81.74% &nbsp;|&nbsp; **Time:** 390.26s (GPU)

---

### Architecture Flowchart

```mermaid
flowchart TD
    A["🖼️ Input
    3 × 32 × 32 — RGB image"]

    B["Conv2d — 3 → 64 filters, 3×3, pad=1
    1,728 weights + 64 biases = 1,792 params
    Output: 64 × 32 × 32"]

    C["ReLU → MaxPool2d 2×2
    Output: 64 × 16 × 16"]

    D["Conv2d — 64 → 128 filters, 3×3, pad=1
    73,728 weights + 128 biases = 73,856 params
    Output: 128 × 16 × 16"]

    E["ReLU → MaxPool2d 2×2
    Output: 128 × 8 × 8"]

    F["Conv2d — 128 → 256 filters, 3×3, pad=1
    294,912 weights + 256 biases = 295,168 params
    Output: 256 × 8 × 8"]

    G["ReLU → MaxPool2d 2×2
    Output: 256 × 4 × 4"]

    H["Flatten
    256 × 4 × 4 = 4,096 values"]

    I["Linear — 4,096 → 512
    2,097,152 weights + 512 biases = 2,097,664 params"]

    J["ReLU → Dropout 0.5
    randomly zeros 50% during training"]

    K["Linear — 512 → 10
    5,120 weights + 10 biases = 5,130 params"]

    L[" Output — 10 class scores"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style D fill:#CECBF6,stroke:#534AB7,color:#26215C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#CECBF6,stroke:#534AB7,color:#26215C
    style G fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style H fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style I fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style J fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style K fill:#FAC775,stroke:#854F0B,color:#412402
    style L fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Parameter Table

| Layer | Output Shape | Weights | Biases | Params | Memory (FP32) |
|-------|-------------|---------|--------|--------|---------------|
| Input | 3 × 32 × 32 | — | — | — | 12,288 B |
| Conv1 + ReLU | 64 × 32 × 32 | 1,728 | 64 | 1,792 | 7,168 B |
| MaxPool1 | 64 × 16 × 16 | — | — | — | — |
| Conv2 + ReLU | 128 × 16 × 16 | 73,728 | 128 | 73,856 | 295,424 B |
| MaxPool2 | 128 × 8 × 8 | — | — | — | — |
| Conv3 + ReLU | 256 × 8 × 8 | 294,912 | 256 | 295,168 | 1,180,672 B |
| MaxPool3 | 256 × 4 × 4 | — | — | — | — |
| Flatten | 4,096 | — | — | — | — |
| FC1 + ReLU | 512 | 2,097,152 | 512 | 2,097,664 | 8,390,656 B |
| Dropout(0.5) | 512 | — | — | — | — |
| FC2 | 10 | 5,120 | 10 | 5,130 | 20,520 B |
| **Total** | | **2,472,640** | **970** | **2,473,610** | **≈ 9.43 MB** |

> The effective weight-only footprint at FP32 is ~4.59 MB (parameter count × 4 bytes, excluding optimizer state and metadata).

---

## 4. ADMM Binary — CIFAR-10 (From Scratch)

**File:** `admm_cnn_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` (same architecture, **no Dropout**)

**Precision:** Binary $\{-\alpha, +\alpha\}$ &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 75.75% &nbsp;|&nbsp; **Time:** 461s (GPU)

---

### Architecture Difference vs FP32

The `CIFAR_CNN` architecture is identical to Section 3 **except** the classifier has no `Dropout`. ADMM's penalty term $\frac{\rho}{2}\|W - G + \lambda\|^2$ already acts as implicit regularization, reducing the need for explicit Dropout.

```python
# FP32 version (Section 3):         # ADMM from-scratch version:
nn.Linear(4096, 512),                nn.Linear(4096, 512),
nn.ReLU(inplace=True),               nn.ReLU(),
nn.Dropout(0.5),          →          # Dropout removed
nn.Linear(512, 10)                   nn.Linear(512, 10)
```

---

### Binary vs Ternary Projection

| | Ternary (MNIST) | Binary (CIFAR-10) |
|--|--|--|
| Allowed values | $\{-\alpha, 0, +\alpha\}$ | $\{-\alpha, +\alpha\}$ |
| Projection rule | threshold at $\pm 0.5$ | always assign $\pm 1$ |
| Sparsity | yes — some weights → 0 | no — every weight is $\pm 1$ |
| Bits per weight | ~1.58 bits | 1 bit |
| CIFAR-10 accuracy | — | 75.75% |

---

### ADMM Training Flowchart

```mermaid
flowchart TD
    A["Random Initialization
    W ← random FP32
    G ← copy of W  |  λ ← zeros"]

    B["W-step
    loss = CrossEntropy + ρ/2 × ‖W − G + λ‖²
    Backpropagate via Adam"]

    C["G-step — Binary Projection
    V = W + λ
    α = mean(|V|)
    G = α × sign(V)"]

    D["λ-step
    λ = λ + (W − G)"]

    E{"Converged?"}

    F["Final binary model
    ≈ 1.15 MB — Accuracy: 75.75%"]

    A --> B --> C --> D --> E
    E -- No --> B
    E -- Yes --> F

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style C fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#FAC775,stroke:#854F0B,color:#412402
    style F fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

## 5. ADMM Binary — CIFAR-10 (Pretrained)

**File:** `admm_cnn_pretrained_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` (with Dropout, same as FP32 baseline)

**Precision:** Binary $\{-\alpha, +\alpha\}$ &nbsp;|&nbsp; **Starting point:** `cifar10_cnn_fp32.pth` (81.74% accuracy) &nbsp;|&nbsp; **Accuracy:** 80.54%

---

### Why Pretrained Weights Help

Starting from a well-trained FP32 model means $W$ is already in a good region of the loss landscape. The ADMM loop only needs to **nudge** weights toward binary values rather than learn features from scratch.

| | From Scratch | From Pretrained |
|--|--|--|
| Initial W | random | well-trained (81.74%) |
| ADMM task | learn features AND quantize | quantize only |
| Final accuracy | 75.75% | **80.54%** |
| Training time | 461s | 468s |

> **~5% accuracy gain for essentially zero extra training cost.**

---

### Pretrained ADMM Pipeline

```mermaid
flowchart TD
    A["FP32 Pretrained Weights
    cifar10_cnn_fp32.pth — 81.74% accuracy"]

    B["Load into CIFAR_CNN
    5-layer architecture with Dropout
    G = W  |  λ = zeros"]

    C["W-step
    Fine-tune with ADMM penalty
    loss = CE + ρ/2 ‖W − G + λ‖²"]

    D["G-step — Binary Projection
    α = mean(|V|)  where  V = W + λ
    G = α × sign(V)"]

    E["λ-step
    λ = λ + (W − G)"]

    F{"Converged?"}

    G["Final binary model
    ≈ 1.15 MB — Accuracy: 80.54%"]

    A --> B --> C --> D --> E --> F
    F -- No --> C
    F -- Yes --> G

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style C fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style D fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#FAC775,stroke:#854F0B,color:#412402
    style G fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

## Summary

| # | File | Layers | Precision | Accuracy | Size |
|---|------|--------|-----------|----------|------|
| 1 | FP32_mnist | 4 (2C+2FC) | FP32 | 98.93% | 1.68 MB |
| 2 | admm_cnn_mnist | 4 (2C+2FC) | Ternary | 98.92% | 422 KB |
| 3 | FP32_cifar10 | 5 (3C+2FC) | FP32 | 81.74% | ~4.59 MB |
| 4 | admm_cnn_cifar10 | 5 (3C+2FC) | Binary | 75.75% | ~1.15 MB |
| 5 | admm_cnn_pretrained | 5 (3C+2FC) | Binary | **80.54%** | ~1.15 MB |

**Key takeaway:** ADMM achieves 4× compression on MNIST with only 0.14% accuracy drop. Using pretrained weights before ADMM binary quantization on CIFAR-10 recovers ~5% accuracy over training from scratch at virtually no extra cost.

---

[← Back to main README](README.md)
