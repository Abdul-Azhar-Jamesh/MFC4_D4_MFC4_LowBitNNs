# Extremely-low-bit-neural-networks
Implementation of extremely low-bit neural networks using ADMM-based quantization for efficient deep learning.


# D4_MFC4_LowBitNNs

Project repository for Low-Bit Neural Networks (LowBitNNs) — implementations, training scripts, and experiments for quantized/low-precision neural networks used in the D4 / MFC4 project.

> Short: research and experiments on training and evaluating neural networks using low-bit (quantized) weights/activations and techniques to preserve accuracy while reducing model size and compute.

Table of contents
- [Features](#features)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Experiments & reproducibility](#experiments--reproducibility)
- [Citation](#citation)
- [Contributing](#contributing)
- [License & contact](#license--contact)

## Features
- Implementations of low-bit quantization methods (weights and/or activations).
- Training scripts with configurable optimizers, schedulers, and quantization hyperparameters.
- Evaluation and logging utilities to report accuracy, model size, and quantization statistics.
- Example configs for common datasets (CIFAR-10, CIFAR-100, ImageNet) and architectures (ResNet-family, MobileNet-style).
- Utilities for exporting quantized models.

## Repository structure
(If any path names differ in your repo, update them accordingly.)
```
├── configs/               # YAML/JSON configs for experiments
├── data/                  # dataset handling, download scripts
├── models/                # model definitions (quantized layers & helpers)
├── scripts/               # convenience scripts (train, eval, export)
├── experiments/           # saved experiment logs & results
├── utils/                 # training/eval utilities, logging, metrics
├── requirements.txt       # Python dependencies
└── README.md              # this file
```

## Requirements
- Python 3.8+
- PyTorch (version compatible with your GPU environment, e.g., 1.10+)
- Other dependencies in `requirements.txt` (e.g., torchvision, tqdm, yaml, numpy)

Install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you don't have a requirements file, a minimal set:
```bash
pip install torch torchvision pyyaml tqdm numpy
```

## Quick start
1. Prepare dataset (example: CIFAR-10)
```bash
# If the repo provides a data download script:
python scripts/download_data.py --dataset cifar10 --out data/
# Or rely on torchvision datasets in the training script.
```

2. Train a baseline or quantized model
```bash
# Example (replace script and config names with actual ones in repo)
python scripts/train.py --config configs/resnet_cifar10_quant.yaml
```

3. Evaluate a trained checkpoint
```bash
python scripts/eval.py --checkpoint experiments/checkpoint.pth --dataset cifar10
```

Notes:
- Config files contain dataset, optimizer, scheduler, quantization bits and other hyperparameters.
- Provide GPU id(s) via `CUDA_VISIBLE_DEVICES` or script CLI flags.

## Training
- Typical CLI options:
  - `--config`: path to experiment config
  - `--epochs`: number of epochs
  - `--batch-size`: batch size
  - `--lr`: initial learning rate
  - `--bits-w`: number of bits for weights
  - `--bits-a`: number of bits for activations
  - `--resume`: checkpoint to resume training from
- Example:
```bash
python scripts/train.py \
  --config configs/resnet_cifar10_quant.yaml \
  --epochs 200 \
  --batch-size 128 \
  --bits-w 4 \
  --bits-a 4
```

## Evaluation
- Evaluation scripts load a checkpoint and compute accuracy, top-k metrics, and optionally report model size and quantization statistics.
- Example:
```bash
python scripts/eval.py --checkpoint experiments/resnet_q4a4_ckpt.pth --dataset cifar10 --batch-size 256
```

## Experiments & reproducibility
- Keep seeds consistent for reproducibility (examples in configs).
- Record environment (PyTorch & CUDA versions), config file, and exact commit SHA used for experiments.
- Save full experiment logs (training curves, final metrics, and checkpoints) in `experiments/<run-name>/`.

Suggested reproducibility checklist:
- Commit SHA + config file used.
- System specs (GPU, CUDA, cuDNN, OS).
- Random seeds.
- Exact pip freeze output.

## Model export
- If the project includes model export utilities, use them to convert quantized models to TorchScript or ONNX for deployment:
```bash
python scripts/export.py --checkpoint experiments/ckpt.pth --format onnx --out models/onnx/
```

## Results (example)
Include a table of key experiment results here. Example (replace with your actual results):
| Model | Dataset | Bits (W/A) | Top-1 Acc | Size |
|-------|---------|------------:|----------:|-----:|
| ResNet-20 (full) | CIFAR-10 | 32/32 | 91.2% | 1.2 MB |
| ResNet-20 (quant) | CIFAR-10 | 4/4 | 90.1% | 0.15 MB |

## Citation
If you use this repo in your work, please cite the project. Example:
```
@misc{LowBitNNs2026,
  title = {D4_MFC4_LowBitNNs},
  author = {Project / Group},
  year = {2026},
  howpublished = {GitHub repository},
  note = {https://github.com/sandhiyaa031/D4_MFC4_LowBitNNs}
}
```

## Contributing
- Open an issue to discuss major changes or experimental ideas.
- Fork the repo, create a feature branch, and open a pull request.
- Include tests or reproducible configs for changes to training/eval code.
- Keep code style consistent and document new configuration options.

## License & contact
- Add a LICENSE file to specify the project license. If not present, consider an open-source license such as MIT, Apache-2.0, or BSD.
- For questions or collaborations, contact: `mfcpjt` (GitHub: mfcpjt) or open an issue in the repository.

Acknowledgements
- Thanks to contributors and any referenced papers or toolkits used for quantization/low-bit training.

