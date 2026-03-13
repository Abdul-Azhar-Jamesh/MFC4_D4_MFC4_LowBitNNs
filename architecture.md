# Architecture Reference

Complete layer-by-layer breakdown, data flow, and dimension analysis for every model in this project — covering both PyTorch and MATLAB implementations.

---

## Table of Contents

| # | Notebook / Script | Dataset | Framework | Type | Precision |
|---|-------------------|---------|-----------|------|-----------|
| 1 | [FP32_mnist.ipynb](#1-fp32-baseline--mnist-pytorch) | MNIST | PyTorch | SimpleCNN (4 layers) | FP32 |
| 2 | [admm_cnn_mnist.ipynb](#2-admm-ternary--mnist-pytorch) | MNIST | PyTorch | SimpleCNN (4 layers) | Ternary (2-bit) |
| 3 | [FP32_cifar10.ipynb](#3-fp32-baseline--cifar-10-pytorch) | CIFAR-10 | PyTorch | CIFAR_CNN (5 layers) | FP32 |
| 4 | [admm_cnn_cifar10.ipynb](#4-admm-binary--cifar-10-from-scratch-pytorch) | CIFAR-10 | PyTorch | CIFAR_CNN (5 layers) | Binary (1-bit) |
| 5 | [admm_cnn_pretrained_cifar10.ipynb](#5-admm-binary--cifar-10-pretrained-pytorch) | CIFAR-10 | PyTorch | CIFAR_CNN (5 layers) | Binary (1-bit) |
| 6 | [STE_quantization_experiments.mlx](#6-ste-experiments--mnist-matlab) | MNIST | MATLAB | 2-layer MLP | FP32 / INT16 / INT8 / Binary |
| 7 | [ADMM_quantization.mlx](#7-admm-quantization--mnist-matlab) | MNIST | MATLAB | 2-layer MLP | Ternary (ADMM) |
| 8 | [CIFAR_10_quantization.mlx](#8-cnn--cifar-10-matlab) | CIFAR-10 | MATLAB | 5-layer CNN | FP32 + INT8 PTQ |
| 9 | [Raspberry Pi Deployment](#9-raspberry-pi-deployment-pipeline) | MNIST | MATLAB Coder → C++ | INT8 | Integer-only inference |


## PART A — PyTorch Implementations

---

## 1. FP32 Baseline — MNIST (PyTorch)

**File:** `FP32_mnist.ipynb` &nbsp;|&nbsp; **Model:** `SimpleCNN` &nbsp;|&nbsp; **Dataset:** MNIST (28×28 grayscale, 10 classes)

**Precision:** FP32 &nbsp;|&nbsp; **Optimizer:** Adam (lr=1e-3) &nbsp;|&nbsp; **Epochs:** 5 &nbsp;|&nbsp; **Accuracy:** 98.93% &nbsp;|&nbsp; **Time:** ~352s (GPU)

---

### Architecture Flowchart

```mermaid
flowchart TD
    A["Input — 1×28×28"]
    B["Conv1 — 32 filters · →32×28×28"]
    C["ReLU + MaxPool → 32×14×14"]
    D["Conv2 — 64 filters · →64×14×14"]
    E["ReLU + MaxPool → 64×7×7"]
    F["Flatten → 3,136"]
    G["FC1 — 3136→128 · ReLU"]
    H["FC2 — 128→10"]
    I["Output — argmax → class"]

    A-->B-->C-->D-->E-->F-->G-->H-->I

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style D fill:#CECBF6,stroke:#534AB7,color:#26215C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style G fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style H fill:#FAC775,stroke:#854F0B,color:#412402
    style I fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Dimension-by-Dimension Walkthrough

**Input → Conv1 (1×28×28 → 32×28×28)**

The image enters as a tensor `[1, 28, 28]` — 1 grayscale channel, 28 pixels tall, 28 wide. Conv2d applies 32 learnable filters each sized `3×3`. With `padding=1`, a 1-pixel zero border is added around the image before filtering — this keeps spatial dimensions exactly unchanged. Each filter slides across the entire 28×28 surface and produces one 28×28 output activation map. With 32 filters, output is `[32, 28, 28]`.

> **Weight count:** Each filter covers `1 channel × 3 × 3 = 9` values → 32 filters × 9 = **288 weights** + 32 biases = **320 parameters**.

**Conv1 → MaxPool1 (32×28×28 → 32×14×14)**

ReLU is applied elementwise — every negative activation becomes 0. Tensor shape stays `[32, 28, 28]`. MaxPool2d with a 2×2 window and stride 2 tiles non-overlapping 2×2 blocks across each feature map, keeping only the maximum in each block. This halves both spatial dimensions: `28 / 2 = 14`. Output: `[32, 14, 14]`. Pooling has zero learnable parameters.

**MaxPool1 → Conv2 (32×14×14 → 64×14×14)**

The second Conv2d has 64 filters, each `3×3` but now operating across all 32 input channels simultaneously. Each filter has `32 × 3 × 3 = 288` values. With `padding=1`, output remains 14×14. Output: `[64, 14, 14]`.

> **Weight count:** 64 filters × 288 values = **18,432 weights** + 64 biases = **18,496 parameters**.

**Conv2 → MaxPool2 → Flatten (64×14×14 → 3,136)**

ReLU, shape unchanged. MaxPool halves 14→7. Output: `[64, 7, 7]`. Flatten reshapes the 3D tensor into a 1D vector: `64 × 7 × 7 = 3,136 values`.

**Flatten → FC1 → FC2 → Output (3,136 → 128 → 10)**

FC1 connects every one of the 3,136 inputs to every one of 128 neurons: `3,136 × 128 = 401,408 weights` + 128 biases — the heaviest layer. ReLU follows. FC2 maps 128 → 10: one score per digit class. The class with the highest raw logit is the prediction.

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

## 2. ADMM Ternary — MNIST (PyTorch)

**File:** `admm_cnn_mnist.ipynb` &nbsp;|&nbsp; **Model:** `MNIST_CNN` (same architecture as Section 1)

**Precision:** Ternary $\{-\alpha, 0, +\alpha\}$ &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 98.92% &nbsp;|&nbsp; **Deployed size:** 422 KB

> The neural network architecture is **identical** to Section 1. What changes is how weights are trained and stored.

---

### ADMM Training Loop

```mermaid
flowchart TD
    A["Init — W←FP32, G←W, λ←0"]
    B["W-step — CE + ρ‖W−G+λ‖² → Adam"]
    C["G-step — V=W+λ, α=VᵀQ/QᵀQ, G=αQ"]
    D["λ-step — λ = λ + W − G"]
    E{"Converged?"}
    F["Done — int8 Q + α · 422 KB"]

    A-->B-->C-->D-->E
    E--No-->B
    E--Yes-->F

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style C fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#FAC775,stroke:#854F0B,color:#412402
    style F fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### How ADMM Changes Training

**W-step:** Standard cross-entropy is augmented with the quadratic penalty $\frac{\rho}{2}\|W - G + \lambda\|^2$. This acts like a rubber band pulling continuous weights $W$ toward the discrete target $G$. As $\rho$ increases, the pull strengthens. An extragradient (predict-then-correct) update handles the curved loss surface near the discrete constraint.

**G-step:** Given $V = W + \lambda$, find the best ternary approximation $G = \alpha \cdot Q$ where $Q \in \{-1, 0, +1\}$. The closed-form solution for $\alpha$ given $Q$ is $\alpha = V^T Q / Q^T Q$, and given $\alpha$, the optimal $Q$ rounds $V/\alpha$ and clips to $\{-1, 0, +1\}$. These two steps alternate 5 times for convergence.

**λ-step:** If $W = G$ exactly, the dual update is zero. If there is a residual gap, $\lambda$ grows, increasing the penalty in the next W-step. This self-correcting mechanism drives convergence without manually tuning a convergence condition.

---

### ADMM Variable Roles

| Variable | Type | Role |
|----------|------|------|
| $W$ — continuous | FP32 | Trainable weights, updated via backprop each mini-batch |
| $G$ — quantized target | Ternary `int8` | Discrete approximation — what $W$ converges toward |
| $\lambda$ — dual | FP32 | Tracks accumulated gap between $W$ and $G$; enforces $W = G$ |
| $\rho$ — penalty | scalar | Controls how strongly $W$ is pulled toward $G$ |
| $\alpha$ — scale | FP32 per layer | Learned scalar; maps $\{-1,0,+1\}$ to $\{-\alpha,0,+\alpha\}$ |

---

### Inference Flowchart (After Quantization)

```mermaid
flowchart LR
    A["Input 1×28×28"]
    B["Conv1 αQ"]
    C["ReLU+Pool"]
    D["Conv2 αQ"]
    E["ReLU+Pool"]
    F["Flatten 3136"]
    G["FC1 αQ"]
    H["ReLU"]
    I["FC2 αQ"]
    J["Output 10"]

    A-->B-->C-->D-->E-->F-->G-->H-->I-->J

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

## 3. FP32 Baseline — CIFAR-10 (PyTorch)

**File:** `FP32_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` &nbsp;|&nbsp; **Dataset:** CIFAR-10 (32×32 RGB, 10 classes)

**Precision:** FP32 &nbsp;|&nbsp; **Optimizer:** Adam (lr=1e-3) &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 81.74% &nbsp;|&nbsp; **Time:** 390.26s (GPU)

---

### Architecture Flowchart

```mermaid
flowchart TD
    A["Input — 3×32×32"]
    B["Conv1 — 64 filters · →64×32×32"]
    C["ReLU + MaxPool → 64×16×16"]
    D["Conv2 — 128 filters · →128×16×16"]
    E["ReLU + MaxPool → 128×8×8"]
    F["Conv3 — 256 filters · →256×8×8"]
    G["ReLU + MaxPool → 256×4×4"]
    H["Flatten → 4,096"]
    I["FC1 — 4096→512 · ReLU"]
    J["Dropout 0.5"]
    K["FC2 — 512→10"]
    L["Output — 10 scores"]

    A-->B-->C-->D-->E-->F-->G-->H-->I-->J-->K-->L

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

### Dimension-by-Dimension Walkthrough

**Input → Conv1 (3×32×32 → 64×32×32)**

Each CIFAR-10 image is `[3, 32, 32]` — 3 RGB channels at 32×32. Conv2d applies 64 filters each `3×3` across all 3 channels. With `padding=1`, output remains 32×32 spatially. Weight count: `64 × 3 × 3 × 3 = 1,728` + 64 biases. Output: `[64, 32, 32]`.

**Conv1 → MaxPool1 (64×32×32 → 64×16×16)**

ReLU leaves shape unchanged. MaxPool with stride 2 halves each dimension: `32 / 2 = 16`. Output: `[64, 16, 16]`.

**MaxPool1 → Conv2 (64×16×16 → 128×16×16)**

128 filters across 64 input channels: `128 × 64 × 3 × 3 = 73,728 weights`. Channel count doubles — the network is building more complex feature combinations from the edge/texture detectors found in layer 1. Output: `[128, 16, 16]`.

**Conv2 → MaxPool2 (128×16×16 → 128×8×8)**

MaxPool halves 16→8. Output: `[128, 8, 8]`.

**MaxPool2 → Conv3 (128×8×8 → 256×8×8)**

256 filters over 128 input channels: `256 × 128 × 3 × 3 = 294,912 weights`. Channels double again — at this depth, filters respond to object parts (patches of fur, wheels, wings). Output: `[256, 8, 8]`.

**Conv3 → MaxPool3 → Flatten (256×8×8 → 4,096)**

MaxPool halves 8→4. Output: `[256, 4, 4]`. Flatten: `256 × 4 × 4 = 4,096 values`.

**FC1 → Dropout → FC2 → Output (4,096 → 512 → 10)**

FC1: `4,096 × 512 = 2,097,152 weights` — the single heaviest layer in the network. Dropout zeros 50% of the 512 neurons randomly during training, preventing any neuron from becoming essential and forcing robust distributed representations. At test time, Dropout is disabled. FC2: 512 → 10.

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

> Effective weight-only footprint: ~4.59 MB (parameter count × 4 bytes, excluding optimizer state).

---

## 4. ADMM Binary — CIFAR-10 From Scratch (PyTorch)

**File:** `admm_cnn_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` (same architecture, **no Dropout**)

**Precision:** Binary $\{-\alpha, +\alpha\}$ &nbsp;|&nbsp; **Epochs:** 20 &nbsp;|&nbsp; **Accuracy:** 75.75% &nbsp;|&nbsp; **Time:** 461s (GPU)

---

### Architecture Difference vs FP32

Identical to Section 3 except `Dropout(0.5)` is removed. ADMM's penalty term already acts as implicit regularization — adding Dropout on top would over-regularize.

```python
# FP32 (Section 3):        # ADMM from scratch:
nn.Linear(4096, 512),       nn.Linear(4096, 512),
nn.ReLU(inplace=True),      nn.ReLU(),
nn.Dropout(0.5),     →      # Dropout removed
nn.Linear(512, 10)          nn.Linear(512, 10)
```

### Binary vs Ternary Projection

| | Ternary (MNIST) | Binary (CIFAR-10) |
|--|--|--|
| Allowed values | $\{-\alpha, 0, +\alpha\}$ | $\{-\alpha, +\alpha\}$ |
| Projection rule | threshold at $\pm 0.5$ | always assign $\pm 1$ |
| Sparsity | yes — some weights become 0 | no — every weight is nonzero |
| Bits per weight | ~1.58 bits | 1 bit |
| CIFAR-10 accuracy | — | 75.75% |

---

### ADMM Training Flowchart

```mermaid
flowchart TD
    A["Init — W←random, G←W, λ←0"]
    B["W-step — CE + ρ‖W−G+λ‖² → Adam"]
    C["G-step — α=mean|V|, G=α·sign(V)"]
    D["λ-step — λ = λ + W − G"]
    E{"Converged?"}
    F["Done — binary · 1.15 MB · 75.75%"]

    A-->B-->C-->D-->E
    E--No-->B
    E--Yes-->F

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style C fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#FAC775,stroke:#854F0B,color:#412402
    style F fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

## 5. ADMM Binary — CIFAR-10 Pretrained (PyTorch)

**File:** `admm_cnn_pretrained_cifar10.ipynb` &nbsp;|&nbsp; **Model:** `CIFAR_CNN` (with Dropout)

**Precision:** Binary &nbsp;|&nbsp; **Starting point:** `cifar10_cnn_fp32.pth` (81.74%) &nbsp;|&nbsp; **Accuracy:** 80.54%

### Why Pretrained Weights Help

| | From Scratch | From Pretrained |
|--|--|--|
| Initial W | random | well-trained (81.74%) |
| ADMM task | learn features AND quantize | quantize only |
| Final accuracy | 75.75% | **80.54%** |
| Training time | 461s | 468s |

The pretrained $W$ already encodes strong feature representations. ADMM only nudges these toward binary values instead of learning from noise. ~5% accuracy recovery for just 7 extra seconds.

---

### Pretrained ADMM Pipeline

```mermaid
flowchart TD
    A["FP32 Pretrained — 81.74%"]
    B["Load CIFAR_CNN — G=W, λ=0"]
    C["W-step — CE + ρ‖W−G+λ‖²"]
    D["G-step — G = α·sign(W+λ)"]
    E["λ-step — λ = λ + W − G"]
    F{"Converged?"}
    G["Done — binary · 1.15 MB · 80.54%"]

    A-->B-->C-->D-->E-->F
    F--No-->C
    F--Yes-->G

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style C fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style D fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#FAC775,stroke:#854F0B,color:#412402
    style G fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

## PART B — MATLAB Implementations

> **Note:** MATLAB's Deep Learning Toolbox uses single-precision (FP32) by default. All three MATLAB files share the same `.idx`-format MNIST binary reader (`loadMNISTImages`, `loadMNISTLabels`). Training is done on 10,000 of the 60,000 training images (as set in the code via `num_train = 10000`) for faster iteration.

---

## 6. STE Experiments — MNIST (MATLAB)

**File:** `STE_quantization_experiments.mlx` &nbsp;|&nbsp; **Dataset:** MNIST &nbsp;|&nbsp; **Architecture:** 2-layer MLP

This file contains **four experiments** run sequentially — an FP32 baseline and three QAT variants using the Straight-Through Estimator at decreasing bit widths. All share the same MLP architecture.

---

### Shared MLP Architecture

A **2-layer fully connected network** — no convolutions. Images are loaded as flat 784-dimensional vectors.

```
Input:   784 values  (28×28 pixel image flattened to a column vector)
Hidden:  128 neurons (Sigmoid activation)
Output:  10 neurons  (Softmax → class probabilities)
```

**Why 784?** Each MNIST image is 28×28 = 784 pixels. Every pixel intensity (0–255, normalized to 0–1) becomes one element in a 784-element column vector. The spatial arrangement of pixels is completely discarded — the MLP treats the image as a bag of 784 independent features.

**Weight matrix dimensions (MATLAB column-major convention):**

```
W1:  [784 × 128]   — 128 hidden neurons, each with 784 incoming weights
W2:  [128 × 10]    — 10 output neurons, each with 128 incoming weights
b1:  [128 × 1]     — one bias per hidden neuron
b2:  [10  × 1]     — one bias per output neuron
```

**Forward pass (MATLAB notation):**

```matlab
Z1 = W1' * X + b1    % [128 × batch] — W1' transposes to [128×784], X is [784×batch]
A1 = sigmoid(Z1)     % [128 × batch] — element-wise sigmoid
Z2 = W2' * A1 + b2   % [10  × batch] — W2' transposes to [10×128]
A2 = softmax(Z2)     % [10  × batch] — output probabilities
```

> **Why the transpose (`W'`):** MATLAB stores `W1` as `[784 × 128]` (rows = input neurons, columns = hidden neurons). To multiply weight matrix against input batch `X [784 × batch]`, we need the weight matrix in `[128 × 784]` orientation — hence `W1'`. This is purely a MATLAB convention; mathematically it is identical to the standard `W · x` notation used in textbooks.

---

### Experiment 6A — FP32 Baseline MLP

**Hyperparameters:** lr=0.1, epochs=20, batch=100, He initialization, SGD

```mermaid
flowchart TD
    A["Input X — 784×batch"]
    B["Hidden — W1ᵀX+b1 → Sigmoid → 128"]
    C["Output — W2ᵀA1+b2 → Softmax → 10"]
    D["Cross-Entropy Loss"]
    E["Backprop + SGD — update W1, W2"]

    A-->B-->C-->D-->E-->A

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style C fill:#FAC775,stroke:#854F0B,color:#412402
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#B5D4F4,stroke:#185FA5,color:#042C53
```

**He initialization:** Weights drawn from $\mathcal{N}(0,\, \sqrt{2/n_{\text{in}}})$. For layer 1: $n_{\text{in}} = 784$ → `std ≈ 0.0505`. This scales weights so that the variance of each layer's output matches the variance of its input, preventing gradient explosion/vanishing at initialization. Code: `W1 = randn(784, 128) * sqrt(2.0 / 784)`.

**Numerical stability in Softmax:** Before computing `exp(Z2)`, the code subtracts the column-wise maximum: `Z2 = Z2 − max(Z2, [], 1)`. This leaves the softmax value unchanged mathematically (max cancels in numerator and denominator) but prevents `exp` of large numbers from overflowing to `Inf`.

**Gradient shapes verification:**

```
dZ2 = A2 − Y_onehot        → [10 × batch]
dW2 = A1 * dZ2'            → [128 × batch] × [batch × 10] = [128 × 10]  ✓ matches W2
db2 = sum(dZ2, 2)          → [10 × 1]                                    ✓ matches b2
dA1 = W2 * dZ2             → [128 × 10]  × [10 × batch]  = [128 × batch]
dZ1 = dA1 .* A1 .* (1−A1) → [128 × batch]  (sigmoid derivative)
dW1 = X * dZ1'             → [784 × batch] × [batch × 128] = [784 × 128] ✓ matches W1
```

---

### Experiment 6B — INT16 QAT (Straight-Through Estimator)

**Bit width:** 16 bits &nbsp;|&nbsp; **Range:** $[-32767,\, +32767]$ &nbsp;|&nbsp; **Levels:** 65,535

```mermaid
flowchart TD
    A["W_real — FP32 accumulator"]
    B["Quantize fwd — W_q = round(W/s)×s, s=max/32767"]
    C["Forward — W_q·X → sigmoid → softmax → CE loss"]
    D["STE Backward — ∂round≈1, compute dW normally"]
    E["Update W_real — W_real -= lr·dW"]

    A-->B-->C-->D-->E-->A

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#B5D4F4,stroke:#185FA5,color:#042C53
```

**The STE trick explained:** The `round()` function is a staircase — its derivative is exactly 0 almost everywhere (flat between integers) with undefined spikes at integers. If you backprop through `round()` literally, every gradient becomes zero and the network stops learning entirely. STE replaces the true derivative of `round()` with 1 — passing the gradient straight through as if `round()` were just the identity function `f(x) = x`. This is mathematically incorrect but practically it works because the real weights move in the direction that would reduce the loss if quantization were removed, which is usually the right direction.

**Why maintain real weights?** Each gradient update step changes weights by roughly `lr × gradient`. At INT16 precision, `scale ≈ max_weight / 32767`. If `max_weight ≈ 1`, then `scale ≈ 3×10⁻⁵`. A gradient update of `0.001` would change the real weight by `0.001` but the quantized weight only by `round(0.001 / 3×10⁻⁵) ≈ 33 levels` — still visible. However, at INT8 or binary precision, many small updates would round to zero entirely. The real weights act as a lossless accumulator that only rounds to the nearest discrete level when needed for the forward pass.

---

### Experiment 6C — INT8 QAT (Straight-Through Estimator)

**Bit width:** 8 bits &nbsp;|&nbsp; **Range:** $[-127,\, +127]$ &nbsp;|&nbsp; **Levels:** 255

Structurally identical to 6B with `int8_max = 127.0`. The quantization is 256× coarser in range — each weight snaps to one of only 255 levels instead of 65,535. Despite this, MNIST accuracy only drops marginally because the MLP is over-parameterized relative to the task complexity.

```mermaid
flowchart TD
    A["W_real — FP32 accumulator"]
    B["Quantize fwd — W_q = round(W/s)×s, s=max/127"]
    C["Forward — W_q·X → sigmoid → softmax → CE loss"]
    D["STE Backward — ∂round≈1, compute dW normally"]
    E["Update W_real — W_real -= lr·dW"]

    A-->B-->C-->D-->E-->A

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#B5D4F4,stroke:#185FA5,color:#042C53
```

---

### Experiment 6D — Binary QAT (Straight-Through Estimator)

**Bit width:** 1 bit &nbsp;|&nbsp; **Values:** $\{-1, +1\}$ only &nbsp;|&nbsp; **lr:** 0.01 (reduced — binary training is unstable at high lr) &nbsp;|&nbsp; **epochs:** 15

```mermaid
flowchart TD
    A["W_real — FP32, clipped to −1…+1"]
    B["Binarize fwd — W_bin = sign(W_real)"]
    C["Forward — W_bin·X → sigmoid → softmax → CE loss"]
    D["STE Backward — ∂sign≈1, compute dW normally"]
    E["Update + clip — W_real = clip(W_real−lr·dW, −1,+1)"]

    A-->B-->C-->D-->E-->A

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style D fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style E fill:#B5D4F4,stroke:#185FA5,color:#042C53
```

**Why clip to $[-1, +1]$?** The real weights serve as a continuous proxy for binary weights. If a real weight drifts to, say, `+5`, it would need a gradient of magnitude `>5` to push it below 0 and flip its binary assignment — which may never happen. Clipping ensures every real weight stays within one gradient step of potentially flipping, keeping the model's effective capacity from collapsing.

**Why lower lr (0.01 vs 0.1)?** Binary quantization noise is much larger than INT8 — every weight value is equally wrong in one direction. Large gradient steps cause binary assignments to flip chaotically each batch, preventing convergence. The lower learning rate dampens this oscillation.

---

### STE Experiment Summary

| Experiment | Bits | Weight Values | Scale formula | Accuracy |
|-----------|------|--------------|--------------|---------|
| 6A — FP32 | 32 | continuous | — | ~98.6% |
| 6B — INT16 QAT | 16 | 65,535 levels | `max/32767` | ~98.5% |
| 6C — INT8 QAT | 8 | 255 levels | `max/127` | ~98.0% |
| 6D — Binary QAT | 1 | $\{-1, +1\}$ | fixed | ~93–95% |

---

## 7. ADMM Quantization — MNIST (MATLAB)

**File:** `ADMM_quantization.mlx` &nbsp;|&nbsp; **Dataset:** MNIST &nbsp;|&nbsp; **Architecture:** 2-layer MLP (same as Section 6)

**Quantization:** $\{0, \pm\alpha, \pm2\alpha\}$ (N=1, five levels) &nbsp;|&nbsp; **Accuracy:** 88.82% &nbsp;|&nbsp; **Time:** 21.56s (CPU) &nbsp;|&nbsp; **ρ=0.5, lr=0.1, decay=0.995**

---

### Architecture

Same 2-layer MLP as Section 6: `784 → 128 → 10`. Sigmoid hidden activation, Softmax output, He init, SGD with per-epoch lr decay of 0.995.

**Key difference from STE:** STE simply ignores quantization during backprop. ADMM explicitly maintains three variable sets ($W$, $G$, $\lambda$) and uses a constrained optimization formulation. The discrete constraint is enforced not by pretending it doesn't exist, but by iteratively projecting onto the nearest valid point in the discrete set.

---

### ADMM Variable Initialization

```
W1: [784 × 128]   — real-valued weights (He init)
W2: [128 × 10]    — real-valued weights (He init)
G1: [784 × 128]   — initialized to copy of W1
G2: [128 × 10]    — initialized to copy of W2
λ1: [784 × 128]   — initialized to all zeros
λ2: [128 × 10]    — initialized to all zeros
α1, α2            — scalar scaling factors, both initialized to 1.0
ρ  = 0.5          — ADMM penalty parameter (higher → stronger coupling)
N  = 1            — quantization level: {0, ±α, ±2α} (five levels total)
```

**Why N=1 gives five levels?** With `N=1`, `max_mult = 2^1 = 2`, so integer levels $q \in \{-2, -1, 0, +1, +2\}$ → five values. Combined with learned $\alpha$: weights take values in $\{-2\alpha, -\alpha, 0, +\alpha, +2\alpha\}$.

---

### Full ADMM Training Loop

```mermaid
flowchart TD
    A["Init — W He-init, G=W, λ=0, ρ=0.5"]
    B["Forward — sigmoid → softmax → ∇f"]
    C["W-step — dW += ρ(W−G+λ), W -= lr·dW"]
    D["G-step — V=W+λ, 5× α=VᵀQ/QᵀQ, G=αQ"]
    E["λ-step — λ = λ + W − G"]
    F["lr ×= 0.995 — eval on G1,G2"]
    G{"epoch < 30?"}
    H["Done — 88.82% · 21.56s CPU"]

    A-->B-->C-->D-->E-->F-->G
    G--Yes-->B
    G--No-->H

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style C fill:#B5D4F4,stroke:#185FA5,color:#042C53
    style D fill:#5DCAA5,stroke:#0F6E56,color:#04342C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style G fill:#FAC775,stroke:#854F0B,color:#412402
    style H fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### The `iterative_quantization` Function — G-Step Detail

This function is the mathematical core of the ADMM MATLAB implementation. Given a continuous matrix $V$ and level $N$, it finds the best factorization $G = \alpha \cdot Q$ where $Q \in \{0, \pm 1, \ldots, \pm 2^N\}$.

```matlab
function [G, alpha] = iterative_quantization(V, N)
    max_mult = 2^N;               % = 2 for N=1
    v = V(:);                     % flatten to column vector

    alpha = max(abs(v)) / max_mult;   % safe initial scale
    if alpha == 0, alpha = 1; end

    q = round(v / alpha);             % initial integer assignment
    q = clip(q, -max_mult, max_mult); % enforce integer range

    for iter = 1:5                    % alternating optimization
        num = v' * q;
        den = q' * q;
        if den > 0
            alpha = num / den;        % optimal α given Q: α = VᵀQ / QᵀQ
        end
        alpha = max(alpha, 1e-8);    % prevent division by zero

        v_scaled = v / alpha;
        q = round(v_scaled);          % optimal Q given α
        q = clip(q, -max_mult, max_mult);
    end

    G = alpha * reshape(q, size(V)); % reconstruct matrix
end
```

**Why the closed form $\alpha = V^T Q / Q^T Q$ is optimal:** We want to minimize $\|V - \alpha Q\|^2$ over scalar $\alpha$. Taking the derivative with respect to $\alpha$ and setting to zero: $-2V^T Q + 2\alpha Q^T Q = 0$ → $\alpha = V^T Q / Q^T Q$. This is a standard least-squares solution for a single scalar.

**Why 5 iterations converge:** Each step of the alternation strictly reduces $\|V - \alpha Q\|^2$ (the optimal $\alpha$ given $Q$ cannot increase the objective, and vice versa). Since the objective is non-negative and bounded below by 0, the sequence must converge. In practice, 5 iterations reach within machine precision of the fixed point.

---

### ADMM vs STE Comparison (MATLAB, MNIST MLP)

| Feature | STE (Sec. 6) | ADMM (Sec. 7) |
|---------|-------------|--------------|
| Quantization enforced by | ignoring gradient (STE) | explicit ADMM penalty + projection |
| Variables tracked | W only | W, G, λ, α per layer |
| Quantization set | $\{-1,+1\}$ or INT grid | $\{0, \pm\alpha, \pm 2\alpha\}$ — learned $\alpha$ |
| Training complexity | simple — 1 variable per layer | 3× variables + projection step |
| Accuracy (MNIST MLP) | ~93% binary, ~98% INT8 | 88.82% (5-level) |
| Training time | ~66s GPU (binary) | 21.56s CPU |
| Memory footprint | ~13 KB (binary) | ~103 KB |
| Training data used | 10,000 images | 10,000 images |

> **Why is ADMM accuracy lower than INT8 STE?** The ADMM model uses 5 discrete levels (which includes zeros, reducing effective capacity compared to binary) and runs on CPU. The INT8 STE uses 255 levels and keeps full weight resolution during training with only the quantization step in the forward pass. ADMM imposes a harder constraint — the final model's weights *must* lie exactly in the discrete set, whereas STE models use dequantized (rounded-back-to-float) weights at inference.

---

## 8. CNN — CIFAR-10 (MATLAB)

**File:** `CIFAR_10_quantization.mlx` &nbsp;|&nbsp; **Dataset:** CIFAR-10 &nbsp;|&nbsp; **Framework:** MATLAB Deep Learning Toolbox

**Approach:** Full FP32 CNN training followed by **Post-Training Quantization (PTQ)** to INT8 — no quantization-aware training.

---

### Architecture

A **5-block CNN** with BatchNormalization after every Conv layer — key difference from the PyTorch CIFAR-10 CNN which has no BatchNorm.

```
imageInputLayer([32 32 3])
↓
convolution2dLayer(3, 32, 'same') → batchNormalizationLayer → reluLayer → maxPooling2dLayer(2, stride=2)
↓
convolution2dLayer(3, 64, 'same') → batchNormalizationLayer → reluLayer → maxPooling2dLayer(2, stride=2)
↓
convolution2dLayer(3, 128,'same') → batchNormalizationLayer → reluLayer → maxPooling2dLayer(2, stride=2)
↓
fullyConnectedLayer(256) → reluLayer
↓
fullyConnectedLayer(10)  → softmaxLayer → classificationLayer
```

---

### Architecture Flowchart

```mermaid
flowchart TD
    A["Input — 32×32×3"]
    B["Conv 32ch + BN + ReLU · →32×32×32"]
    C["MaxPool → 16×16×32"]
    D["Conv 64ch + BN + ReLU · →16×16×64"]
    E["MaxPool → 8×8×64"]
    F["Conv 128ch + BN + ReLU · →8×8×128"]
    G["MaxPool → 4×4×128"]
    H["Flatten → 2,048"]
    I["FC1 — 2048→256 · ReLU"]
    J["FC2 — 256→10 · Softmax"]
    K["Output — FP32: 79.30% / INT8: ~79%"]

    A-->B-->C-->D-->E-->F-->G-->H-->I-->J-->K

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style D fill:#CECBF6,stroke:#534AB7,color:#26215C
    style E fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style F fill:#CECBF6,stroke:#534AB7,color:#26215C
    style G fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style H fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style I fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style J fill:#FAC775,stroke:#854F0B,color:#412402
    style K fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Dimension-by-Dimension Walkthrough

**Data Loading and Reshaping**

CIFAR-10 `.mat` files store `data` as `[10000 × 3072]` — 10,000 images, each flattened. The code reshapes and permutes:

```matlab
XTrain = permute(reshape(XTrain_All, 32, 32, 3, []), [2 1 3 4]) / 255.0
```

`reshape` turns `[3072 × N]` into `[32 × 32 × 3 × N]`. `permute([2 1 3 4])` swaps rows and columns (dimension 1 and 2), converting from MATLAB's column-major native format to the `[H × W × C × N]` convention that `imageInputLayer` expects. Dividing by 255 normalizes to `[0, 1]`.

**Block 1: Input → 32×32×32**

`convolution2dLayer(3, 32, 'Padding', 'same')` applies 32 filters of size 3×3 with same padding — output remains 32×32 spatially, 32 feature maps deep. Weight count: `32 × 3 × 3 × 3 = 864` + 32 biases. `batchNormalizationLayer` normalizes each channel's activations to zero mean and unit variance per mini-batch, then applies learned scale/shift parameters. This stabilizes training and allows higher learning rates without careful weight initialization. MaxPool halves spatial dims: `32 → 16`. Output: `[16 × 16 × 32]`.

**Block 2: 16×16×32 → 8×8×64**

64 filters on 32 input channels: `64 × 32 × 3 × 3 = 18,432` weights. Channels double — network builds more complex feature combinations. MaxPool: `16 → 8`. Output: `[8 × 8 × 64]`.

**Block 3: 8×8×64 → 4×4×128**

128 filters on 64 input channels: `128 × 64 × 3 × 3 = 73,728` weights. Channels double again. MaxPool: `8 → 4`. Output: `[4 × 4 × 128]`.

**Flatten → FC (2,048 → 256 → 10)**

`4 × 4 × 128 = 2,048 values`. Note this is smaller than PyTorch's `4 × 4 × 256 = 4,096` — the MATLAB CNN reaches only 128 channels at the third conv block (vs 256 in PyTorch). FC1: `2,048 × 256 = 524,288 weights`. No Dropout here — BatchNorm already provides regularization. FC2: `256 × 10`.

**BatchNorm vs Dropout — design decision:**

| | PyTorch CIFAR CNN | MATLAB CIFAR CNN |
|--|--|--|
| Regularization method | Dropout(0.5) after FC1 | BatchNorm after every conv |
| Conv channel depth | 64 → 128 → 256 | 32 → 64 → 128 |
| FC hidden size | 512 | 256 |
| FP32 accuracy | 81.74% | 79.30% |

---

### Post-Training Quantization (PTQ) Pipeline

```mermaid
flowchart TD
    A["Train FP32 · SGDM · 50 ep · 79.30%"]
    B["Extract layerGraph — loop layers"]
    C{"Has Weights?"}
    D["INT8 — W_q = round(W/s)×s, s=max/127"]
    E["Replace layer in graph"]
    F["assembleNetwork — no retraining"]
    G["Eval — ~79% accuracy · 0.62 MB"]

    A-->B-->C
    C--Yes-->D-->E-->C
    C--No-->F-->G

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style C fill:#FAC775,stroke:#854F0B,color:#412402
    style D fill:#CECBF6,stroke:#534AB7,color:#26215C
    style E fill:#CECBF6,stroke:#534AB7,color:#26215C
    style F fill:#9FE1CB,stroke:#0F6E56,color:#04342C
    style G fill:#C0DD97,stroke:#3B6D11,color:#173404
```

**Why PTQ works well here:** CIFAR-10 CNN weights trained with BatchNorm tend to have well-bounded, near-Gaussian distributions. Symmetric INT8 scaling (`max/127`) captures the full dynamic range in 255 levels — enough precision that per-weight rounding error is small. BatchNorm's internal scale/shift parameters absorb any systematic offset from weight quantization, further buffering accuracy loss.

**PTQ vs QAT trade-off:**

| | PTQ (this section) | QAT (Section 6B–6D) |
|--|--|--|
| Quantization time | seconds | full training loop |
| Training data needed | none (or tiny calibration set) | full dataset |
| Accuracy at INT8 | negligible drop (<1%) | negligible drop |
| Accuracy at 1-bit | catastrophic | recoverable with STE |

---

### Training Options Detail

```matlab
trainingOptions('sgdm',
  'InitialLearnRate', 0.01,
  'LearnRateSchedule', 'piecewise',
  'LearnRateDropPeriod', 15,     % drop every 15 epochs
  'LearnRateDropFactor', 0.1,    % multiply by 0.1
  'MaxEpochs', 50,
  'MiniBatchSize', 128)
```

The piecewise schedule decays lr: epoch 1→15 uses `0.01`, epoch 16→30 uses `0.001`, epoch 31→50 uses `0.0001`. Early epochs take large exploratory steps; later epochs fine-tune within the found minimum.

---

## 9. Raspberry Pi Deployment Pipeline

**Goal:** Run the ADMM-quantized MNIST model on a Raspberry Pi using integer-only arithmetic — bypassing the Pi's slow floating-point unit entirely for the weight-multiply operations.

---

### Full Pipeline Flowchart

```mermaid
flowchart TD
    A["ADMM training — ternary G1,G2 · 422 KB"]
    B["classify_mnist_int8.m — int32 accumulators"]
    C["MATLAB Coder — ARM Cortex-A · C++ target"]
    D["codegen → arm-g++ · standalone binary"]
    E["Raspberry Pi — ±1 weights: adds only · 138 FP muls"]

    A-->B-->C-->D-->E

    style A fill:#D3D1C7,stroke:#5F5E5A,color:#2C2C2A
    style B fill:#CECBF6,stroke:#534AB7,color:#26215C
    style C fill:#F5C4B3,stroke:#993C1D,color:#4A1B0C
    style D fill:#FAC775,stroke:#854F0B,color:#412402
    style E fill:#C0DD97,stroke:#3B6D11,color:#173404
```

---

### Why Integer-Only Inference?

The Raspberry Pi (Models 3/4) has a hardware FPU, but floating-point multiply-accumulate takes 4–8 clock cycles vs 1 cycle for integer operations on the ARM Cortex-A pipeline. For a standard neural network, the dominant cost is matrix-vector multiply (weight × activation for every neuron). With ternary weights $\{-1, 0, +1\}$ the inner product degenerates completely:

- Weight `0`: skip — zero cost
- Weight `+1`: `acc += x` — one integer addition
- Weight `−1`: `acc -= x` — one integer subtraction

**There are zero floating-point multiplications in the inner loop.** The only floating-point operation per layer is one multiply to apply the learned scale $\alpha$ to the accumulated integer sum — 138 FP32 multiplications total per image (128 neurons in FC1 + 10 in FC2), compared to 421,408 without quantization.

**Memory comparison on Pi:**

| | FP32 baseline | ADMM ternary |
|--|--|--|
| Weight storage | float32 × 421,642 = 1.68 MB | int8 × 421,642 + 2 × float32 = 422 KB |
| RAM needed | 1.68 MB + activations | 422 KB + activations |
| Inner loop operation | FP32 multiply-add | integer add or subtract |
| FP32 muls per image | 421,408 | 138 (scale only) |
| Estimated speedup | 1× | ~4× (memory) + ~3× (compute) |

---

## Summary

| # | File | Framework | Layers | Precision | Accuracy | Size |
|---|------|-----------|--------|-----------|----------|------|
| 1 | FP32_mnist | PyTorch | 4 (2C+2FC) | FP32 | 98.93% | 1.68 MB |
| 2 | admm_cnn_mnist | PyTorch | 4 (2C+2FC) | Ternary | 98.92% | 422 KB |
| 3 | FP32_cifar10 | PyTorch | 5 (3C+2FC) | FP32 | 81.74% | ~4.59 MB |
| 4 | admm_cnn_cifar10 | PyTorch | 5 (3C+2FC) | Binary | 75.75% | ~1.15 MB |
| 5 | admm_cnn_pretrained | PyTorch | 5 (3C+2FC) | Binary | **80.54%** | ~1.15 MB |
| 6A | STE_experiments (FP32) | MATLAB | 2FC | FP32 | ~98.6% | ~413 KB |
| 6B | STE_experiments (INT16) | MATLAB | 2FC | INT16 QAT | ~98.5% | ~208 KB |
| 6C | STE_experiments (INT8) | MATLAB | 2FC | INT8 QAT | ~98.0% | ~104 KB |
| 6D | STE_experiments (Binary) | MATLAB | 2FC | Binary QAT | ~93–95% | ~13 KB |
| 7 | ADMM_quantization | MATLAB | 2FC | Ternary ADMM | 88.82% | ~103 KB |
| 8 | CIFAR_10_quantization | MATLAB | 5 (3C+2FC) | FP32 + INT8 PTQ | 79.30% / ~79% | 2.48 / ~0.62 MB |
| 9 | Pi deployment | MATLAB Coder → C++ | 2FC | INT8 ternary | 98.92% | 422 KB |

**Key takeaways across all experiments:**
- ADMM (PyTorch CNN) achieves **4× compression on MNIST with only 0.14% accuracy drop** — best result in the project.
- STE enables QAT down to 1-bit with minimal code changes — the real-weight accumulator pattern is portable and easy to implement.
- PTQ (MATLAB CIFAR-10) is the fastest deployment path — quantization finishes in seconds with negligible accuracy loss at INT8, but cannot recover accuracy at lower bit widths without retraining.
- Pretrained initialization before binary ADMM (Section 5) gives ~5% free accuracy recovery over random initialization at virtually zero extra training cost.
- Ternary weights on Raspberry Pi eliminate all weight-multiply operations — only integer additions remain in the inner loop, enabling efficient and practical edge inference.

---

[← Back to main README](README.md)
