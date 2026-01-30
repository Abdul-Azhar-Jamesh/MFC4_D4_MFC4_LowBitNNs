import json
import matplotlib.pyplot as plt

def load_metrics(path):
    with open(path, "r") as f:
        return json.load(f)

fp32 = load_metrics("logs_fp32/metrics.json")
binary = load_metrics("logs_binary/metrics.json")
ternary = load_metrics("logs_ternary/metrics.json")

epochs_fp32 = range(1, len(fp32["test_acc"]) + 1)
epochs_bin = range(1, len(binary["test_acc"]) + 1)
epochs_ter = range(1, len(ternary["test_acc"]) + 1)

# ---- Accuracy vs Epoch ----
plt.figure(figsize=(8,5))
plt.plot(epochs_fp32, fp32["test_acc"], label="FP32")
plt.plot(epochs_bin, binary["test_acc"], label="Binary")
plt.plot(epochs_ter, ternary["test_acc"], label="Ternary")

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("CIFAR-10 Accuracy vs Epoch")
plt.legend()
plt.grid(True)
plt.show()

# ---- Training Loss vs Epoch ----
plt.figure(figsize=(8,5))
plt.plot(fp32["train_loss"], label="FP32")
plt.plot(binary["train_loss"], label="Binary")
plt.plot(ternary["train_loss"], label="Ternary")

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Loss vs Epoch")
plt.legend()
plt.grid(True)
plt.show()
