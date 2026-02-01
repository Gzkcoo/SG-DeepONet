import torch
import torch.nn as nn
from torch.utils.data.dataloader import default_collate
from timeit import default_timer
import utils
import json
import sys
import os
import transforms as T
from scheduler import WarmupMultiStepLR
import network
import datetime
from torch.utils.data import RandomSampler
from torchvision.transforms import Compose
from dataset import LDataset
import matplotlib.pyplot as plt
import numpy as np


loss_history_val_LOSS = []
loss_history_train_LOSS = []

def plot_loss():
    global loss_history_val_LOSS
    global loss_history_train_LOSS

    # loss可视化
    # 绘制loss曲线图
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, args.epoch+1), loss_history_train_LOSS, label="Train Loss")  # 蓝色圆点线
    plt.plot(args.epochs, loss_history_val_LOSS, 'ro-', label="Validation Loss")  # 红色圆点线

    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(os.path.join('./train_vis_result/our', 'loss.png'), dpi=300, bbox_inches='tight')


def train_one_epoch(model, criterion, optimizer, lr_scheduler,
                    dataloader, device, epoch, with_source):

    global loss_history_train_LOSS

    model.train()

    train_l1 = 0
    train_mse = 0
    train_loss = 0

    t1 = default_timer()
    for data, location, label in dataloader:
        optimizer.zero_grad()
        data, location, label = data.to(device), location.to(device), label.to(device)
        if with_source == 1:  # 判断是否使用震源频率、水平位置数据
            source = torch.cat([location], dim=1)
            output = model(data, source)
        else:
            output = model(data)
        loss, loss_g1v, loss_g2v = criterion(output, label)
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_g1v_val = loss_g1v.item()
        loss_g2v_val = loss_g2v.item()

        lr_scheduler.step()
        train_l1 += loss_g1v_val
        train_mse += loss_g2v_val
        train_loss += loss_val

    train_loss /= len(dataloader)
    train_l1 /= len(dataloader)
    train_mse /= len(dataloader)

    loss_history_train_LOSS.append(train_loss)

    t2 = default_timer()
    print('Train epoch [{:d}/{:d}] , Loss = {:.6f}, MAELoss = {:.6f}, MSELoss = {:.6f}, using {:.6f}s'.format(
        epoch+1, args.epoch, train_loss, train_l1, train_mse, t2 - t1))


def evaluate(model, criterion, dataloader, device, with_source):

    global loss_history_val_LOSS
    model.eval()

    test_loss = 0
    test_l1 = 0
    test_mse = 0

    with torch.no_grad():
        t1 = default_timer()
        for data, location, label in dataloader:
            data = data.to(device, non_blocking=True)
            location = location.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            if with_source == 1: # 判断是否使用震源频率、水平位置数据
                source = torch.cat([location], dim=1)
                output = model(data, source)
            else:
                output = model(data)

            loss, loss_g1v, loss_g2v = criterion(output, label)

            test_l1 += loss_g1v.item()
            test_mse += loss_g2v.item()
            test_loss += loss.item()

    test_loss /= len(dataloader)
    test_l1 /= len(dataloader)
    test_mse /= len(dataloader)

    t2 = default_timer()

    loss_history_val_LOSS.append(test_loss)

    print('Test Loss = {:.6f}, MAELoss = {:.6f}, MSELoss = {:.6f}, using {:.6f}s'.format(
        test_loss, test_l1, test_mse,  t2 - t1))
    return test_loss

def train(args):

    print(args)
    torch.backends.cudnn.benchmark = True

    with open('dataset_config.json') as f:
        try:
            ctx = json.load(f)[args.dataset]
        except KeyError:
            print('Unsupported dataset.')
            sys.exit()

    ctx['file_size'] = 500  # 一个.npy文件内有500条数据
    # 地震观测数据归一化为[-1, 1]，归一化前取值范围为[ctx['data_min'], ctx['data_max']]
    transform_data = Compose([
        T.LogTransform(k=args.k),
        T.MinMaxNormalize(T.log_transform(ctx['data_min'], k=args.k), T.log_transform(ctx['data_max'], k=args.k))
    ])
    # 震源频率归一化，归一化前取值范围为[5, 25]
    transform_frequency = Compose([
        T.MinMaxNormalize(5, 25)        # frequency
    ])
    # 震源水平位置归一化，归一化前取值范围为[0, 700]
    transform_location = Compose([
        T.MinMaxNormalize(0, 700)       # location
    ])
    # 速度图归一化，归一化前取值范围为[ctx['label_min'], ctx['label_max']]
    transform_label = Compose([
        T.MinMaxNormalize(ctx['label_min'], ctx['label_max'])
    ])

    # 输入输出归一化为 [-1, 1]
    print('Loading training data')
    dataset_train = LDataset(
        args.train_anno,  # 训练数据集路径
        preload=True,
        sample_ratio=1,
        file_size=ctx['file_size'],
        transform_data=transform_data,
        transform_source=transform_location,
        transform_label=transform_label
    )

    print('Loading validation data')
    dataset_valid = LDataset(
        args.val_anno,  # 测试数据集路径
        preload=True,
        sample_ratio=1,
        file_size=ctx['file_size'],
        transform_data=transform_data,
        transform_source=transform_location,
        transform_label=transform_label
    )

    train_sampler = RandomSampler(dataset_train)
    valid_sampler = RandomSampler(dataset_valid)

    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=args.batch_size,
        sampler=train_sampler, num_workers=args.workers,
        pin_memory=True, drop_last=True, collate_fn=default_collate)

    dataloader_valid = torch.utils.data.DataLoader(
        dataset_valid, batch_size=args.batch_size,
        sampler=valid_sampler, num_workers=args.workers,
        pin_memory=True, collate_fn=default_collate)

    print('Creating model')
    if args.model not in network.model_dict:
        print('Unsupported model.')
        sys.exit()
    model = network.model_dict[args.model](layer_sizes_t=args.layer_sizes).to(args.device)  # 需要自己在network.py中定义模型结构

    # Define loss function
    l1loss = nn.L1Loss()  # MAE
    l2loss = nn.MSELoss()  # MSE

    def criterion(pred, gt):
        loss_g1v = l1loss(pred, gt)
        loss_g2v = l2loss(pred, gt)

        loss = args.lambda_g1v * loss_g1v + args.lambda_g2v * loss_g2v
        return loss, loss_g1v, loss_g2v

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    # scheduler
    warmup_iters = args.lr_warmup_epochs * len(dataloader_train)
    lr_milestones = [len(dataloader_train) * m for m in args.lr_milestones]
    lr_scheduler = WarmupMultiStepLR(
        optimizer, milestones=lr_milestones, gamma=args.lr_gamma,
        warmup_iters=warmup_iters, warmup_factor=1e-5)

    print('Start training')
    best_loss = 10
    chp = 1

    for epoch in range(0, args.epoch):
        train_one_epoch(model, criterion, optimizer, lr_scheduler, dataloader_train,
                        args.device, epoch, args.with_source)

        loss = evaluate(model, criterion, dataloader_valid, args.device, args.with_source)

        checkpoint = {
            'model': model.state_dict()}

        if loss < best_loss:
            utils.save_on_master(
                checkpoint,
                os.path.join('./trained_models/our/training', 'checkpoint.pth'))
            best_loss = loss
            chp = epoch
            print('current best loss: ', best_loss)
            print('current best epoch: ', chp)

    plot_loss()


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='FCN Training')
    parser.add_argument('-d', '--device', default='cuda', help='device')
    parser.add_argument('-ds', '--dataset', default='flatvel-b-L', type=str, help='dataset name')
    parser.add_argument('-fs', '--file-size', default=None, type=int, help='number of samples in each npy file')

    # Path related
    parser.add_argument('-ap', '--anno-path', default='split_files', help='annotation files location')
    parser.add_argument('-t', '--train_anno', default='flatvel_b_train_L.txt', help='name of train anno')
    parser.add_argument('-v', '--val_anno', default='flatvel_b_val_L.txt', help='name of val anno')

    # Model related
    parser.add_argument('--with_source', default=1, type=int, help='data with source or not')  # 1：使用地震频率、水平位置数据   0：不使用
    parser.add_argument('-m', '--model', default='InversionDeepOnet2', type=str, help='inverse model name')  # 自己定义的模型名
    parser.add_argument('--layer_sizes', type=int, default=[5, 256, 256, 256, 512], help='trunk_net layer sizes')

    # Training related
    parser.add_argument('-b', '--batch_size', default=64, type=int)
    parser.add_argument('--lr', default=0.0001, type=float, help='initial learning rate')
    parser.add_argument('-lm', '--lr_milestones', nargs='+', default=[10], type=int, help='decrease lr on milestones')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--weight-decay', default=1e-4, type=float, help='weight decay (default: 1e-4)')
    parser.add_argument('--lr-gamma', default=0.9, type=float, help='decrease lr by a factor of lr-gamma')
    parser.add_argument('--lr-warmup-epochs', default=0, type=int, help='number of warmup epochs')
    parser.add_argument('-ep', '--epoch', type=int, default=120, help='epochs in a saved block')
    parser.add_argument('-j', '--workers', default=1, type=int, help='number of data loading workers (default: 16)')
    parser.add_argument('--k', default=1, type=float, help='k in log transformation')
    parser.add_argument('--start-epoch', default=0, type=int, help='start epoch')

    # Loss related
    parser.add_argument('-g1v', '--lambda_g1v', type=float, default=1)
    parser.add_argument('-g2v', '--lambda_g2v', type=float, default=0)

    args = parser.parse_args()

    args.train_anno = os.path.join(args.anno_path, args.train_anno)
    args.val_anno = os.path.join(args.anno_path, args.val_anno)

    return args


if __name__ == '__main__':
    args = parse_args()
    start_time = default_timer()
    train(args)
    end_time = default_timer()
    print(f"Training finished in {end_time - start_time:.2f} seconds")

