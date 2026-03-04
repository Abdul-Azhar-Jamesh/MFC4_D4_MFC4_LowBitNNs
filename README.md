# Extremely-low-bit-neural-networks
Implementation of extremely low-bit neural networks using ADMM-based quantization for efficient deep learning.

# D4_MFC4_LowBitNNs

## Table of Contents

- [Team Members](#team-members)
- [Objective](#objective)
- [Motivation](#motivation)
- [Methodology](#methodology)
  - [Mathematical Technique Used: ADMM](#mathematical-technique-used-admm)
  - [ADMM Update Rules](#admm-update-rules)
  - [Mathematical Technique Used: PINV-based Optimization](#mathematical-technique-used-pinv-based-optimization)
- [Repository structure](#repository-structure)
- [Results](#results)
- [Base / Reference Papers](#-base--reference-papers)
- [Project Outline](#-project-outline)
- [Current Updates](#-current-updates)
- [Challenges Faced](#-challenges-faced)
- [Future Plans](#-future-plans)
- [Project Goal](#-project-goal)

## Team Members

**Group-D4**

- Abdul Azhar Jamesh — CB.SC.U4AIE24301  
- Deepak Prabhu R — CB.SC.U4AIE24312  
- Pranesh M — CB.SC.U4AIE24345  
- Sandhiya D — CB.SC.U4AIE24353  

---

## Objective

To train deep neural networks with **extremely low-bit weights (binary/ternary)** using **ADMM-based discrete optimization**, achieving high compression and faster inference while maintaining acceptable accuracy.

---

## Motivation

Deep learning models require large memory and high computational power, which limits deployment on low-resource devices. By restricting weights to a small discrete set, floating-point multiplications can be replaced by bit-shift operations, reducing both memory usage and computation cost.

This enables practical deployment of neural networks on **edge devices, IoT systems, and embedded hardware**.

---

## Methodology

### Mathematical Technique Used: ADMM

The training problem is formulated as:

Minimize f(W) with respect to W
subject to   W ∈ C

where:

- f(W) is the standard training loss (cross-entropy),
- C is a discrete constraint set (e.g., {-1, 0, +1} or k-bit values).

To handle the discrete constraint, an auxiliary variable G is introduced:

Minimize over W and G:
f(W) + I_C(G)
subject to   W = G

The corresponding augmented Lagrangian is:

L(W,G,λ) = f(W) + I_C(G) + (ρ/2) * ||W - G + λ||²

where λ is the dual variable and ρ is the penalty parameter.

---

## ADMM Update Rules

The optimization is performed by alternating between the following steps:

#### W-step (continuous update)

$$
W^{k+1} = \arg\min_W f(W) + \frac{\rho}{2} \|W - G^k + \lambda^k\|^2
$$


This step updates the continuous weights and is solved approximately using  
stochastic gradient descent with an extragradient scheme.

---

#### G-step (discrete projection)

$$
G^{k+1} = \text{Projection}_C\left(W^{k+1} + \lambda^k\right)
$$

where Projection_C(.) denotes projection onto the discrete set C.  
This is implemented via ternary or k-bit quantization.

---

#### Dual update

$$
\lambda^{k+1} = \lambda^k + W^{k+1} - G^{k+1}
$$

This step updates the dual variable to enforce consistency between the continuous and discrete weights.

---

### Mathematical Technique Used: PINV-based Optimization

#### 1. Problem Formulation

The goal is to train a classifier with compressed discrete weights using a closed-form optimization method.  
Instead of iterative gradient descent, training is formulated as a constrained least-squares problem:

Minimize:

|| H W₀ − Y ||²


subject to:

W ∈ {−α, 0, +α}

where:

- H = hidden feature matrix
- Y = target label matrix
- W₀ = output weights

This transforms neural training into linear algebra followed by discrete projection.

---

### 2. Random Feature Mapping

Inputs are projected into a high-dimensional nonlinear feature space using a fixed random hidden layer:

H = tanh(X*W_r + b)

where:

- X = input dataset **X ∈ ℝ^(N × d)**
- W_r = random weight matrix **W_r ∈ ℝ^(d × h)**
    - h = hidden neurons
- b = bias vector **b ∈ ℝ^(h)**
- tanh = nonlinear activation ->(-1,1)

The hidden layer is not trained. It acts as a random feature generator that increases class separability.

---

### 3. Closed-Form PINV Optimization

The output weights are computed using the pseudoinverse:

W* = H⁺ Y

This solves the least-squares problem .

---

### 4. Discrete Ternary Projection

To compress the model, continuous weights are projected onto a ternary set:

W_q ∈ {−α, 0, +α}

Scaling factor:

α = 1.5 × mean(|W*|)
   -1.5-scaling factor

Projection rule:

- if W* > α/2 → +α   
- if W* < −α/2 → −α
- otherwise → 0

This reduces weight precision to ≈ 1.58 bits while preserving classification structure.

---

### 5. Inference

Prediction uses :

Y_pred = tanh(X W_in + b) W_q

Final class labels are obtained via argmax over output predicted.

---


## Repository structure

```
├── 00_base_papers/          # Base and reference research papers
├── 01_docs/                 # Project ppt
├── 02_PyTorch/FP32/         # Floating Points PyTorch implementations
├── admm_mnist.py            # MNIST Ternary ADMM training script
├── experiments/             # saved experiment logs & results
├── pinv_MNIST.ipynb         # PINV MNIST
├── admm_cnn.ipynb           # Cifar-10 Ternary ADMM training script from scratch
├──admm_cnn_pretrained.ipynb # Cifar-10 Ternary ADMM training script suing pretrained weights from FP32 CNN model 
├── requirements.txt         # Python dependencies
└── README.md                # this file
```
## Framework vs Dataset Comparison

| Dataset  | Python (FP) | Python (Quantized) | MATLAB (FP) | MATLAB (Quantized) |
|----------|------------|-------------------|--------------|--------------------|
| MNIST    | ✅         | ✅                | ✅           | ✅                |
| CIFAR-10 | ✅         | ✅                | ❌           | ❌                |


## Quantization Comparison Results

| Model | Data | Model | W (bits) | A (bits) | Quant | Opt | Size (bits) | Acc (%) | Time (s) | Hardware |
|-------|------|------|----------|----------|--------|------|-------------|---------|----------|----|
| MLP | MNIST | Scratch | 32 | 32 | Floating-point | SGD | 3,440,640 | 98.63 | 32.53 | GPU |
| MLP | MNIST | Scratch | 1 (Binary) | 32 | Binary | ADMM | 212,992 | 93.82 | 66.93 | GPU |
| CNN | MNIST | Scratch | 32 | 32 | Floating-point | SGD | 13,508,608 | 99.10 | 84.98 | GPU |
| CNN | CIFAR-10 | Scratch | 32 | 32 | Floating-point | SGD | 79,204,352 | 81.74 | 397 | GPU |
| CNN | CIFAR-10 | Scratch | 1 (Binary) | 32 | Binary | ADMM | 9,899,008 | 75.75 | 461 | GPU |
| CNN | CIFAR-10 | Pretrained | 1 (Binary) | 32 | Binary | ADMM | 9,899,008 | 80.54 | 468 | GPU |
| PINV | MNIST | - | 1.58 (Ternary) | 32 | Ternary | PINV | 125,824 | 95.30 | 638.64 | CPU |

Convolutional Neural Network: 3 Convolutional Layers + 2 Fully Connected layers

Multi-Layer Perceptron : 2 Fully Connected Layers

## 📚 Base / Reference Papers

This project is based on the following key research works:

1. **[Extremely Low Bit Neural Network: Squeeze the Last Bit Out with ADMM](https://arxiv.org/abs/1707.09870)** — Cong Leng et al., AAAI 2018 (**Main Base Paper**)

2. **[Ternary Weight Networks (TWN)](https://arxiv.org/abs/1605.04711)** — Li et al.

3. **[Quantized Neural Networks: Training Neural Networks with Low Precision Weights and Activations](https://www.jmlr.org/papers/volume18/16-456/16-456.pdf)** — Hubara et al.

4. **[BinaryConnect: Training Deep Neural Networks with Binary Weights during Propagations](https://arxiv.org/abs/1511.00363)** — Courbariaux et al.

5. **[Recent works on 1.58-bit and sub-2-bit neural networks and LLM quantization](https://arxiv.org/abs/2402.17764)**  

---

## 🧠 Project Outline

- Study extremely low-bit neural networks and quantization methods.
- Implement **ADMM-based optimization** to train networks under **discrete weight constraints**.
- Begin experiments on **MNIST** and **CIFAR-10** datasets.
- Extend experiments to **CIFAR-100** and (if feasible) **ImageNet**.
- Evaluate:
  - Full-precision vs low-bit networks
  - Binary vs ternary vs ultra-low-bit models
- Measure:
  - Accuracy
  - Compression ratio
  - Convergence behavior
- Implement both:
  - PyTorch-based deep learning experiments
  - MATLAB-based mathematical prototypes

---

## 🛠️ Current Updates

- ✅ Implemented **ADMM-based ternary quantization** using ADMM in PyTorch on the MNIST dataset.
- ✅ Verified correct ternary projection: weights ∈ {−α, 0, +α}.
- ✅ Achieved:
  - ~95% test accuracy with ternary weights
- ✅ Plotted:
  - Loss convergence curves
  - Accuracy comparison (float vs ternary)
  - Weight histograms showing ternary distribution
- ✅ Verified correctness of:
  - W-step (proximal update)
  - G-step (projection step)
  - λ-step (dual update)

---

## ⚠️ Challenges Faced

- ADMM training is **sensitive to hyperparameters** (ρ, learning rate, schedule).
- Extremely low-bit constraints **significantly reduce model capacity**.
- MATLAB + custom ADMM training loops are **hard to debug and unstable**.
- Training becomes **slow and memory-heavy** without GPU acceleration.
- CIFAR-100 and ImageNet are **much harder** due to fewer samples per class.
- Ensuring **stable convergence under discrete constraints** is non-trivial.

---

## 🚀 Future Plans

-  Extend ADMM quantization experiments to:
  - CIFAR-100
  - Deeper CNNs (ResNet, VGG-style architectures)
-  Implement **hybrid quantization**:
  - Quantize only convolution layers
  - Keep classifier layers in full precision
-  Explore **1.58-bit and sub-2-bit quantization methods** for modern networks and LLMs.
-  Compare:
  - ADMM vs straight-through estimator (STE) training
  - Binary vs ternary vs multi-bit quantization

---

## 🎯 Project Goal 

> To design, implement, and evaluate **extremely low-bit neural networks using ADMM-based discrete optimization**, demonstrating how deep networks can be trained under severe precision constraints while maintaining usable accuracy.

---

