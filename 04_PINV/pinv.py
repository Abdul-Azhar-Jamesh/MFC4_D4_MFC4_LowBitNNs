# ==============================================================
# PINV LOW-BIT NEURAL NETWORK FRAMEWORK
# One-shot Moore–Penrose Training
# Supports: FP32 / Ternary / Binary
# Datasets: MNIST + CIFAR10
# ==============================================================

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import time
from datetime import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# ==============================================================
# 1. QUANTIZATION MODULE
# ==============================================================

def to_fp32(W):
    return W

def to_ternary(W, alpha_scale=1.2):
    alpha = W.abs().mean() * alpha_scale
    Wq = torch.zeros_like(W)
    Wq[W >  alpha/2] =  alpha
    Wq[W < -alpha/2] = -alpha
    return Wq

def to_binary(W):
    alpha = W.abs().mean()
    return torch.sign(W) * alpha


# ==============================================================
# 2. PINV SOLVER CLASS
# ==============================================================

class PINV_Network:

    def __init__(self, input_dim, h_dim, num_classes):
        self.h_dim = h_dim

        # Random fixed projection (ELM philosophy)
        self.W_in = torch.randn(input_dim, h_dim).to(device)
        nn.init.orthogonal_(self.W_in)

        self.b_in = torch.randn(h_dim).to(device) * 0.1

        self.W_out = None


    def feature_map(self, X):
        return torch.tanh(torch.matmul(X, self.W_in) + self.b_in)


    def train_pinv(self, X, Y, mode="ternary"):

        print(f"[{datetime.now()}] Step 1: Feature mapping...")
        H = self.feature_map(X)

        print(f"[{datetime.now()}] Step 2: Moore–Penrose solve...")
        H_pinv = torch.linalg.pinv(H, rcond=1e-2)

        W_fp32 = torch.matmul(H_pinv, Y)

        print(f"[{datetime.now()}] Step 3: Quantization ({mode})...")

        if mode == "fp32":
            self.W_out = to_fp32(W_fp32)
        elif mode == "ternary":
            self.W_out = to_ternary(W_fp32)
        else:
            self.W_out = to_binary(W_fp32)


    def predict(self, X):
        H = self.feature_map(X)
        return torch.matmul(H, self.W_out)


# ==============================================================
# 3. DATA LOADING FUNCTION
# ==============================================================

def load_dataset(name="mnist"):

    if name == "mnist":

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        train = torchvision.datasets.MNIST(
            './data', train=True, download=True, transform=transform)

        test = torchvision.datasets.MNIST(
            './data', train=False, download=True, transform=transform)

        input_dim = 784
        batch_train = 60000
        batch_test  = 10000

    else:

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2023, 0.1994, 0.2010))
        ])

        train = torchvision.datasets.CIFAR10(
            './data', train=True, download=True, transform=transform)

        test = torchvision.datasets.CIFAR10(
            './data', train=False, download=True, transform=transform)

        input_dim = 3072
        batch_train = 50000
        batch_test  = 10000


    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_train, shuffle=False)

    test_loader = torch.utils.data.DataLoader(
        test, batch_size=batch_test, shuffle=False)

    return train_loader, test_loader, input_dim


# ==============================================================
# 4. EVALUATION
# ==============================================================

def evaluate(model, loader):

    imgs, labs = next(iter(loader))

    X = imgs.view(imgs.size(0), -1).to(device)

    outputs = model.predict(X)
    _, pred = torch.max(outputs, 1)

    acc = (pred == labs.to(device)).sum().item() / len(labs) * 100

    return acc


# ==============================================================
# 5. MAIN PIPELINE
# ==============================================================

def run(dataset="mnist", mode="ternary", h_dim=4096):

    print("\n==============================")
    print("DATASET :", dataset.upper())
    print("MODE    :", mode.upper())
    print("==============================")

    train_loader, test_loader, input_dim = load_dataset(dataset)

    # Prepare matrices
    imgs, labs = next(iter(train_loader))

    X = imgs.view(imgs.size(0), -1).to(device)

    Y = nn.functional.one_hot(labs, 10).float().to(device)
    Y = Y * 2 - 1   # map to [-1,1]

    # Build model
    model = PINV_Network(input_dim, h_dim, 10)

    # Train
    start = time.time()
    model.train_pinv(X, Y, mode=mode)
    duration = time.time() - start

    # Test
    acc = evaluate(model, test_loader)

    print("\n----------------------------------")
    print(f"Training Time : {duration:.2f}s")
    print(f"Accuracy      : {acc:.2f}%")
    print("----------------------------------\n")


# ==============================================================
# 6. RUN EXPERIMENTS
# ==============================================================

if __name__ == "__main__":

    # MNIST
    run("mnist",  "fp32")
    run("mnist",  "ternary")
    run("mnist",  "binary")

    # CIFAR-10
    run("cifar", "fp32",   h_dim=8192)
    run("cifar", "ternary",h_dim=8192)
    run("cifar", "binary", h_dim=8192)
