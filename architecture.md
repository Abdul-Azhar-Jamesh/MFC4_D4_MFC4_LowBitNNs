# Architecture Reference

This document covers the complete layer-by-layer breakdown and data flow for every model used in this project.

---

## Table of Contents

| # | Notebook | Dataset | Type | Precision |
|---|----------|---------|------|-----------|
| 1 | [FP32_mnist.ipynb](#1-fp32-baseline--mnist) | MNIST | SimpleCNN (4 layers) | FP32 |
| 2 | [admm_cnn_mnist.ipynb](#2-admm-ternary--mnist) | MNIST | SimpleCNN (4 layers) | Ternary (2-bit) |
| 3 | [FP32_cifar10.ipynb](#3-fp32-baseline--cifar-10) | CIFAR-10 | CIFAR_CNN (5 layers) | FP32 |
| 4 | [admm_cnn_cifar10.ipynb](#4-admm-binary--cifar-10-from-scratch) | CIFAR-10 | CIFAR_CNN (5 layers) | Binary (1-bit) |
| 5 | [admm_cnn_pretrained_cifar10.ipynb](#5-admm-binary--cifar-10-pretrained) | CIFAR-10 | CIFAR_CNN (5 layers) | Binary (1-bit) |

---

## 1. FP32 Baseline — MNIST

**File:** `FP32_mnist.ipynb`  
**Model class:** `SimpleCNN`  
**Dataset:** MNIST (28×28 grayscale, 10 classes)  
**Precision:** 32-bit floating point  
**Optimizer:** Adam (lr = 1e-3)  
**Epochs:** 5  
**Final accuracy:** 98.93%  
**Training time:** ~352 seconds (GPU)

---

### Architecture: 4-Layer CNN

**2 Convolutional layers** for feature extraction, **2 Fully Connected layers** for classification.

---

### Flowchart

```mermaid
flowchart TD
    A["Input\n1 × 28 × 28\n(grayscale image)"]
    B["Conv2d\n1 → 32 filters, 3×3, padding=1\n288 weights + 32 biases = 320 params\nOutput: 32 × 28 × 28"]
    C["ReLU\nzero out negatives"]
    D["MaxPool2d 2×2\nhalve spatial dims\nOutput: 32 × 14 × 14"]
    E["Conv2d\n32 → 64 filters, 3×3, padding=1\n18,432 weights + 64 biases = 18,496 params\nOutput: 64 × 14 × 14"]
    F["ReLU"]
    G["MaxPool2d 2×2\nOutput: 64 × 7 × 7"]
    H["Flatten\n64 × 7 × 7 = 3,136 values"]
    I["Linear\n3,136 → 128\n401,408 weights + 128 biases = 401,536 params"]
    J["ReLU"]
    K["Linear\n128 → 10\n1,280 weights + 10 biases = 1,290 params"]
    L["Output: 10 class scores\nargmax → predicted digit"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L
```

---

### Step-by-Step Data Flow

**Step 1 — Input**

A single grayscale handwritten digit image enters the network.

```
Shape:  1 × 28 × 28
```

---

**Step 2 — Conv Layer 1**

32 filters of size 3×3 scan across the image. Each filter learns to detect a different low-level pattern — vertical edges, horizontal edges, corners, etc. `padding=1` ensures the output has the same spatial size as the input.

```
Weights:  32 × 1 × 3 × 3  =  288
Biases:   32
Total:    320 parameters
Output:   32 × 28 × 28
```

**→ ReLU:** Sets all negative values to zero. This introduces non-linearity — without it, stacking layers would just be one big matrix multiply.

---

**Step 3 — MaxPool 1**

A 2×2 window slides across with stride 2, keeping only the maximum value in each block. This halves both spatial dimensions and makes the features more robust to small translations in the input.

```
No learnable parameters.
Output:  32 × 14 × 14
```

---

**Step 4 — Conv Layer 2**

64 filters of size 3×3 operating on the 32-channel feature maps from the previous layer. This layer combines the low-level features from layer 1 into higher-level patterns (e.g., curves, shapes).

```
Weights:  64 × 32 × 3 × 3  =  18,432
Biases:   64
Total:    18,496 parameters
Output:   64 × 14 × 14
```

**→ ReLU**

---

**Step 5 — MaxPool 2**

Second max pooling operation, again halving spatial dimensions.

```
No learnable parameters.
Output:  64 × 7 × 7
```

---

**Step 6 — Flatten**

The 3D tensor is reshaped into a 1D vector. This bridges the convolutional feature extractor and the fully connected classifier.

```
64 × 7 × 7  =  3,136 values
```

---

**Step 7 — FC Layer 1**

Every one of the 3,136 input values is connected to every one of 128 output neurons. Each neuron computes a weighted sum of all 3,136 features — this is the heaviest layer in the network.

```
Weights:  128 × 3,136  =  401,408
Biases:   128
Total:    401,536 parameters
Output:   128
```

**→ ReLU**

---

**Step 8 — FC Layer 2 (Output)**

Maps the 128 intermediate features to 10 output scores, one per digit class (0–9). The digit with the highest score is the network's prediction.

```
Weights:  10 × 128  =  1,280
Biases:   10
Total:    1,290 parameters
Output:   10
```

---

### Parameter Table

| Layer | Output Shape | Weights | Biases | Params | Memory (FP32) |
|-------|-------------|---------|--------|--------|---------------|
| Input | 1 × 28 × 28 | — | — | — | 3,136 bytes |
| Conv1 + ReLU | 32 × 28 × 28 | 288 | 32 | 320 | 1,280 bytes |
| MaxPool1 | 32 × 14 × 14 | — | — | — | — |
| Conv2 + ReLU | 64 × 14 × 14 | 18,432 | 64 | 18,496 | 73,984 bytes |
| MaxPool2 | 64 × 7 × 7 | — | — | — | — |
| Flatten | 3,136 | — | — | — | — |
| FC1 + ReLU | 128 | 401,408 | 128 | 401,536 | 1,606,144 bytes |
| FC2 | 10 | 1,280 | 10 | 1,290 | 5,160 bytes |
| **Total** | | **421,408** | **234** | **421,642** | **≈ 1.68 MB** |

---

## 2. ADMM Ternary — MNIST

**File:** `admm_cnn_mnist.ipynb`  
**Model class:** `MNIST_CNN` (same architecture as FP32)  
**Dataset:** MNIST  
**Precision:** Ternary — weights constrained to $\{-\alpha, 0, +\alpha\}$  
**Optimizer:** Adam (extragradient proximal update) + ADMM  
**Epochs:** 20  
**Final accuracy:** 98.92%  
**Training time:** ~1,326 seconds (GPU)  
**Deployed size:** 422 KB (vs 1.68 MB FP32)

---

### Architecture: Same 4-Layer CNN + ADMM Quantization

The neural network architecture is **identical** to FP32 MNIST above. What changes is how weights are stored and how training works.

---

### What Changes During ADMM Training

During ADMM training, three sets of variables are tracked per layer for every weight parameter:

| Variable | Type | Role |
|----------|------|------|
| $W$ (continuous) | FP32 | The actual trainable weights, updated via backprop |
| $G$ (quantized target) | Ternary (`int8`) | The discrete approximation — what $W$ should become |
| $\lambda$ (dual) | FP32 | Tracks accumulated error between $W$ and $G$, enforces $W = G$ |

---

### Flowchart (ADMM Training Loop)

```mermaid
flowchart TD
    A["Initialize\nW ← pretrained FP32 weights\nG ← copy of W\nλ ← zeros"]

    B["W-step\nFor each mini-batch:\nloss = CrossEntropy + ρ/2 × ||W - G + λ||²\nBackpropagate and update W via Adam\n(extragradient proximal update)"]

    C["G-step (Ternary Projection)\nV = W + λ\nCompute optimal α = (V·Q)/(Q·Q)\nProject: Q = Π{-1,0,+1}(V/α)\nG = α × Q"]

    D["λ-step (Dual Update)\nλ = λ + (W - G)\naccumulate the gap"]

    E{{"||W - G|| small enough?"}}

    F["Extract final ternary weights\nStore: int8 Q + float32 α per layer\nFinal model ≈ 422 KB"]

    A --> B --> C --> D --> E
    E -- No --> B
    E -- Yes --> F
```

---

### Inference Flowchart (After Quantization)

```mermaid
flowchart LR
    A["Input\n1 × 28 × 28"]
    B["Conv1\nW = α₁ × Q₁\n(ternary weights)"]
    C["ReLU → MaxPool"]
    D["Conv2\nW = α₂ × Q₂"]
    E["ReLU → MaxPool"]
    F["Flatten"]
    G["FC1\nW = α₃ × Q₃"]
    H["ReLU"]
    I["FC2\nW = α₄ × Q₄"]
    J["Output: 10 scores"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

---

### Quantized Storage Table

Each weight stored as `int8` (1 byte) instead of `float32` (4 bytes), plus one `float32` scale $\alpha$ per layer.

| Layer | Weights (int8) | Biases (FP32) | α (FP32) | Total |
|-------|---------------|--------------|----------|-------|
| Conv1 | 288 bytes | 128 bytes | 4 bytes | 420 bytes |
| Conv2 | 18,432 bytes | 256 bytes | 4 bytes | 18,692 bytes |
| FC1 | 401,408 bytes | 512 bytes | 4 bytes | 401,924 bytes |
| FC2 | 1,280 bytes | 40 bytes | 4 bytes | 1,324 bytes |
| **Total** | | | | **≈ 422 KB** |

**Compression: 1.68 MB → 422 KB (~4× smaller), accuracy drop: 0.14%**

---

## 3. FP32 Baseline — CIFAR-10

**File:** `FP32_cifar10.ipynb`  
**Model class:** `CIFAR_CNN`  
**Dataset:** CIFAR-10 (32×32 RGB, 10 classes)  
**Precision:** 32-bit floating point  
**Optimizer:** Adam (lr = 1e-3)  
**Epochs:** 20  
**Final accuracy:** 81.74%  
**Training time:** 390.26 seconds (GPU)

---

### Architecture: 5-Layer CNN

**3 Convolutional layers** for feature extraction (progressively doubling channels), **2 Fully Connected layers** for classification. A `Dropout(0.5)` layer is added between the FC layers to prevent overfitting on the more complex CIFAR-10 dataset.

---

### Flowchart

```mermaid
flowchart TD
    A["Input\n3 × 32 × 32\n(RGB image)"]
    B["Conv2d\n3 → 64 filters, 3×3, padding=1\n1,728 weights + 64 biases = 1,792 params\nOutput: 64 × 32 × 32"]
    C["ReLU"]
    D["MaxPool2d 2×2\nOutput: 64 × 16 × 16"]
    E["Conv2d\n64 → 128 filters, 3×3, padding=1\n73,728 weights + 128 biases = 73,856 params\nOutput: 128 × 16 × 16"]
    F["ReLU"]
    G["MaxPool2d 2×2\nOutput: 128 × 8 × 8"]
    H["Conv2d\n128 → 256 filters, 3×3, padding=1\n294,912 weights + 256 biases = 295,168 params\nOutput: 256 × 8 × 8"]
    I["ReLU"]
    J["MaxPool2d 2×2\nOutput: 256 × 4 × 4"]
    K["Flatten\n256 × 4 × 4 = 4,096 values"]
    L["Linear\n4,096 → 512\n2,097,152 weights + 512 biases = 2,097,664 params"]
    M["ReLU"]
    N["Dropout(0.5)\nrandomly zeros 50% of neurons during training"]
    O["Linear\n512 → 10\n5,120 weights + 10 biases = 5,130 params"]
    P["Output: 10 class scores"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M --> N --> O --> P
```

---

### Step-by-Step Data Flow

**Step 1 — Input**

A 32×32 RGB image with 3 colour channels.

```
Shape:  3 × 32 × 32
```

---

**Step 2 — Conv Layer 1**

64 filters of size 3×3, each looking at all 3 input colour channels simultaneously. Extracts basic colour gradients and edge patterns.

```
Weights:  64 × 3 × 3 × 3  =  1,728
Biases:   64
Total:    1,792 parameters
Output:   64 × 32 × 32
```

**→ ReLU → MaxPool (2×2) → 64 × 16 × 16**

---

**Step 3 — Conv Layer 2**

128 filters operating on the 64-channel feature maps. The channel count doubles — the network is building richer, more complex features from the combinations it found in layer 1.

```
Weights:  128 × 64 × 3 × 3  =  73,728
Biases:   128
Total:    73,856 parameters
Output:   128 × 16 × 16
```

**→ ReLU → MaxPool (2×2) → 128 × 8 × 8**

---

**Step 4 — Conv Layer 3**

256 filters on the 128-channel maps. Again doubling channels. At this depth, the filters respond to high-level object parts — patches of fur, wheels, wings, etc.

```
Weights:  256 × 128 × 3 × 3  =  294,912
Biases:   256
Total:    295,168 parameters
Output:   256 × 8 × 8
```

**→ ReLU → MaxPool (2×2) → 256 × 4 × 4**

---

**Step 5 — Flatten**

```
256 × 4 × 4  =  4,096 values
```

---

**Step 6 — FC Layer 1**

The largest layer. Combines all 4,096 spatial features into a 512-dimensional representation.

```
Weights:  512 × 4,096  =  2,097,152
Biases:   512
Total:    2,097,664 parameters
Output:   512
```

**→ ReLU**

---

**Step 7 — Dropout (0.5)**

During training, randomly sets 50% of the 512 neurons to zero. This prevents the model from over-relying on any single neuron and forces it to learn more robust representations. **Dropout is disabled at test time.**

---

**Step 8 — FC Layer 2 (Output)**

```
Weights:  10 × 512  =  5,120
Biases:   10
Total:    5,130 parameters
Output:   10
```

---

### Parameter Table

| Layer | Output Shape | Weights | Biases | Params | Memory (FP32) |
|-------|-------------|---------|--------|--------|---------------|
| Input | 3 × 32 × 32 | — | — | — | 12,288 bytes |
| Conv1 + ReLU | 64 × 32 × 32 | 1,728 | 64 | 1,792 | 7,168 bytes |
| MaxPool1 | 64 × 16 × 16 | — | — | — | — |
| Conv2 + ReLU | 128 × 16 × 16 | 73,728 | 128 | 73,856 | 295,424 bytes |
| MaxPool2 | 128 × 8 × 8 | — | — | — | — |
| Conv3 + ReLU | 256 × 8 × 8 | 294,912 | 256 | 295,168 | 1,180,672 bytes |
| MaxPool3 | 256 × 4 × 4 | — | — | — | — |
| Flatten | 4,096 | — | — | — | — |
| FC1 + ReLU | 512 | 2,097,152 | 512 | 2,097,664 | 8,390,656 bytes |
| Dropout(0.5) | 512 | — | — | — | — |
| FC2 | 10 | 5,120 | 10 | 5,130 | 20,520 bytes |
| **Total** | | **2,472,640** | **970** | **2,473,610** | **≈ 9.43 MB** |

> Note: The final saved `.pth` file size differs from the theoretical calculation because PyTorch stores additional metadata. The effective weight-only footprint at FP32 is ~4.59 MB (matching the parameter count × 4 bytes, excluding optimizer state).

---

## 4. ADMM Binary — CIFAR-10 (From Scratch)

**File:** `admm_cnn_cifar10.ipynb`  
**Model class:** `CIFAR_CNN` (same architecture, **no Dropout in classifier**)  
**Dataset:** CIFAR-10  
**Precision:** Binary — weights constrained to $\{-\alpha, +\alpha\}$  
**Optimizer:** Adam + ADMM  
**Epochs:** 20  
**Final accuracy:** 75.75%  
**Training time:** 461 seconds (GPU)

---

### Architecture Difference vs FP32 CIFAR-10

The `CIFAR_CNN` architecture is identical to Section 3 **except** the classifier block has no `Dropout`:

```python
# FP32 version (Section 3):
self.classifier = nn.Sequential(
    nn.Linear(256 * 4 * 4, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.5),       # <-- present
    nn.Linear(512, 10)
)

# ADMM from-scratch version (this section):
self.classifier = nn.Sequential(
    nn.Linear(256 * 4 * 4, 512),
    nn.ReLU(),
    nn.Linear(512, 10)     # <-- Dropout removed
)
```

ADMM's penalty term already acts as a form of implicit regularization — the penalty $\frac{\rho}{2}\|W - G + \lambda\|^2$ discourages weights from straying too far from the discrete set, reducing the need for explicit Dropout.

---

### Flowchart

```mermaid
flowchart TD
    A["Input: 3 × 32 × 32"]

    subgraph features["Feature Extractor (frozen architecture)"]
        B["Conv1: 3→64, 3×3 → ReLU → MaxPool\nOutput: 64 × 16 × 16"]
        C["Conv2: 64→128, 3×3 → ReLU → MaxPool\nOutput: 128 × 8 × 8"]
        D["Conv3: 128→256, 3×3 → ReLU → MaxPool\nOutput: 256 × 4 × 4"]
    end

    subgraph classifier["Classifier (no Dropout)"]
        E["Flatten: 4,096"]
        F["FC1: 4096→512 → ReLU"]
        G["FC2: 512→10"]
    end

    subgraph admm["ADMM Binary Quantization"]
        H["W-step: standard backprop\n+ ADMM penalty term"]
        I["G-step: binary projection\nG = α × sign(V)\nV = W + λ"]
        J["λ-step: λ = λ + (W - G)"]
    end

    A --> features --> classifier
    classifier --> admm
    admm -->|"next epoch"| features
```

---

### Binary vs Ternary Projection

This notebook uses **binary** quantization ($Q \in \{-1, +1\}$, no zeros) instead of ternary:

| | Ternary (MNIST) | Binary (CIFAR-10) |
|--|--|--|
| Allowed values | $\{-\alpha, 0, +\alpha\}$ | $\{-\alpha, +\alpha\}$ |
| Projection threshold | $\|V/\alpha\| > 0.5$ | always assign $\pm 1$ |
| Sparsity | yes — some weights become 0 | no — every weight is $\pm 1$ |
| Bits per weight | ~1.58 bits | 1 bit |
| CIFAR-10 accuracy | — | 75.75% |

---

## 5. ADMM Binary — CIFAR-10 (Pretrained)

**File:** `admm_cnn_pretrained_cifar10.ipynb`  
**Model class:** `CIFAR_CNN` (same architecture **with Dropout**, same as FP32 baseline)  
**Dataset:** CIFAR-10  
**Precision:** Binary — weights constrained to $\{-\alpha, +\alpha\}$  
**Optimizer:** Adam + ADMM  
**Epochs:** 20  
**Starting point:** Loads `cifar10_cnn_fp32.pth` (the FP32 baseline from Section 3)  
**Final accuracy:** 80.54% (vs 75.75% from scratch)  
**Training time:** 468 seconds (GPU)

---

### Architecture

Identical to Section 3 (FP32 CIFAR-10), including `Dropout(0.5)`.

---

### Flowchart (Training Pipeline)

```mermaid
flowchart TD
    A["FP32 Pretrained Weights\ncifar10_cnn_fp32.pth\n(81.74% accuracy)"]

    B["Load into CIFAR_CNN\n(same 5-layer architecture\nwith Dropout)"]

    C["Initialize ADMM variables\nG = W  (copy of pretrained weights)\nλ = zeros"]

    D["W-step\nfine-tune with ADMM penalty\nloss = CE + ρ/2 ||W - G + λ||²"]

    E["G-step\nbinary projection\nα = mean(|V|)\nG = α × sign(V)"]

    F["λ-step\nλ = λ + (W - G)"]

    G{{"Converged?"}}

    H["Final binary model\n~1.15 MB\n80.54% accuracy"]

    A --> B --> C --> D --> E --> F --> G
    G -- No --> D
    G -- Yes --> H
```

---

### Why Pretrained Weights Help

Starting from a well-trained FP32 model means $W$ is already in a good region of the loss landscape. The ADMM loop only needs to **nudge** these weights toward binary values rather than learning features from scratch:

| | From Scratch | From Pretrained |
|--|--|--|
| Initial W | random | well-trained (81.74% acc) |
| ADMM task | learn features AND quantize | quantize only |
| Final accuracy | 75.75% | **80.54%** |
| Training time | 461 secs | 468 secs |
| Time difference | — | +7 secs (negligible) |

The ~5% accuracy gain comes essentially for free.

---

## Summary

| # | File | Layers | Precision | Accuracy | Size |
|---|------|--------|-----------|----------|------|
| 1 | FP32_mnist | 4 (2C+2FC) | FP32 | 98.93% | 1.68 MB |
| 2 | admm_cnn_mnist | 4 (2C+2FC) | Ternary | 98.92% | 422 KB |
| 3 | FP32_cifar10 | 5 (3C+2FC) | FP32 | 81.74% | ~4.59 MB |
| 4 | admm_cnn_cifar10 | 5 (3C+2FC) | Binary | 75.75% | ~1.15 MB |
| 5 | admm_cnn_pretrained | 5 (3C+2FC) | Binary | 80.54% | ~1.15 MB |

**Key takeaway:** ADMM achieves 4× compression on MNIST with only 0.14% accuracy drop, and using pretrained weights before ADMM binary quantization on CIFAR-10 recovers ~5% accuracy over training from scratch.

---

[← Back to main README](README.md)
