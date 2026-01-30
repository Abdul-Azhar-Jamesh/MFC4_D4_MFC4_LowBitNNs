import os
import time
import argparse
import json
from datetime import datetime

import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
cudnn.benchmark = True

import torchvision
from tensorboardX import SummaryWriter

from nets.cifar_resnet import *
from utils.preprocessing import *

# -------------------- ARGUMENTS --------------------
parser = argparse.ArgumentParser(description='DoReFa-Net pytorch implementation')

parser.add_argument('--root_dir', type=str, default='./')
parser.add_argument('--data_dir', type=str, default='./data')
parser.add_argument('--log_name', type=str, default='resnet_w1a32')
parser.add_argument('--pretrain', action='store_true', default=False)
parser.add_argument('--pretrain_dir', type=str, default='./ckpt/resnet20_baseline')

parser.add_argument('--cifar', type=int, default=10)

parser.add_argument('--Wbits', type=int, default=1)
parser.add_argument('--Abits', type=int, default=32)

parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--wd', type=float, default=1e-4)

parser.add_argument('--train_batch_size', type=int, default=128)
parser.add_argument('--eval_batch_size', type=int, default=100)
parser.add_argument('--max_epochs', type=int, default=200)

parser.add_argument('--log_interval', type=int, default=10)
parser.add_argument('--use_gpu', type=str, default='0')
parser.add_argument('--num_workers', type=int, default=5)

parser.add_argument('--cluster', action='store_true', default=False)

cfg = parser.parse_args()

cfg.log_dir = os.path.join(cfg.root_dir, 'logs', cfg.log_name)
cfg.ckpt_dir = os.path.join(cfg.root_dir, 'ckpt', cfg.log_name)

os.makedirs(cfg.log_dir, exist_ok=True)
os.makedirs(cfg.ckpt_dir, exist_ok=True)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = cfg.use_gpu

# -------------------- MAIN --------------------
def main():

    # ---- DATASET ----
    if cfg.cifar == 10:
        print('training CIFAR-10 !')
        dataset = torchvision.datasets.CIFAR10
    elif cfg.cifar == 100:
        print('training CIFAR-100 !')
        dataset = torchvision.datasets.CIFAR100
    else:
        raise ValueError('Unknown dataset')

    print('==> Preparing data ..')
    train_dataset = dataset(
        root=cfg.data_dir, train=True, download=True,
        transform=cifar_transform(is_training=True)
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.train_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers
    )

    eval_dataset = dataset(
        root=cfg.data_dir, train=False, download=True,
        transform=cifar_transform(is_training=False)
    )

    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    # ---- MODEL ----
    print('==> Building ResNet..')
    model = resnet20(wbits=cfg.Wbits, abits=cfg.Abits).cuda()

    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=0.9,
        weight_decay=cfg.wd
    )

    lr_schedu = optim.lr_scheduler.MultiStepLR(
        optimizer, [100, 150, 180], gamma=0.1
    )

    criterion = torch.nn.CrossEntropyLoss().cuda()
    summary_writer = SummaryWriter(cfg.log_dir)

    if cfg.pretrain:
        model.load_state_dict(torch.load(cfg.pretrain_dir))

    # -------------------- LOGGING STORAGE --------------------
    train_loss_log = []
    test_acc_log = []

    # -------------------- TRAIN --------------------
    def train(epoch):
        model.train()
        running_loss = 0.0

        start_time = time.time()

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.cuda(), targets.cuda()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % cfg.log_interval == 0:
                duration = time.time() - start_time
                print('%s epoch: %d step: %d cls_loss= %.5f (%d samples/sec)' %
                      (datetime.now(), epoch, batch_idx, loss.item(),
                       cfg.train_batch_size * cfg.log_interval / duration))
                start_time = time.time()

        avg_loss = running_loss / len(train_loader)
        train_loss_log.append(avg_loss)
        summary_writer.add_scalar('train_loss_epoch', avg_loss, epoch)

    # -------------------- TEST --------------------
    def test(epoch):
        model.eval()
        correct = 0

        with torch.no_grad():
            for inputs, targets in eval_loader:
                inputs, targets = inputs.cuda(), targets.cuda()
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                correct += predicted.eq(targets).sum().item()

        acc = 100. * correct / len(eval_dataset)
        test_acc_log.append(acc)

        print('%s------------------------------------------------------ Precision@1: %.2f%%\n'
              % (datetime.now(), acc))

        summary_writer.add_scalar('Precision@1', acc, epoch)

    # -------------------- LOOP --------------------
    for epoch in range(cfg.max_epochs):
        lr_schedu.step()
        train(epoch)
        test(epoch)

        torch.save(
            model.state_dict(),
            os.path.join(cfg.ckpt_dir, 'model_epoch_%d.pth' % epoch)
        )

        # save metrics every epoch
        metrics = {
            "train_loss": train_loss_log,
            "test_acc": test_acc_log
        }

        with open(os.path.join(cfg.log_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)

    summary_writer.close()


if __name__ == '__main__':
    main()
