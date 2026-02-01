import torch
import torch.nn as nn
from sklearn.utils.fixes import percentile
from torch.utils.data.dataloader import default_collate
from timeit import default_timer
import utils
import json
import sys
import os
import transforms as T
import network
import datetime
from torch.utils.data import SequentialSampler
from torchvision.transforms import Compose
from dataset import LDataset
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# Load colormap for velocity map visualization
rainbow_cmap = ListedColormap(np.load('rainbow256.npy'))

def plot_velocity(output, target, path, vmin=None, vmax=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    if vmin is None or vmax is None:
        vmax, vmin = np.max(target), np.min(target)
    im = ax[0].matshow(output, cmap=rainbow_cmap, vmin=vmin, vmax=vmax)
    ax[0].set_title('Prediction', y=1.08)
    ax[1].matshow(target, cmap=rainbow_cmap, vmin=vmin, vmax=vmax)
    ax[1].set_title('Ground Truth', y=1.08)

    for axis in ax:
        axis.set_xticks(range(0, 70, 10))
        axis.set_xticklabels(range(0, 700, 100))
        axis.set_yticks(range(0, 70, 10))
        axis.set_yticklabels(range(0, 700, 100))
        axis.set_ylabel('Depth (m)', fontsize=12)
        axis.set_xlabel('Offset (m)', fontsize=12)

    fig.colorbar(im, ax=ax, shrink=0.75, label='Velocity')
    plt.savefig(path)
    plt.close('all')

def l2_relative_loss(input, target):
    diff = input - target
    l2_norm_diff = torch.norm(diff, p=2, dim=(1, 2, 3))
    l2_norm_target = torch.norm(target, p=2, dim=(1, 2, 3))
    loss = l2_norm_diff / l2_norm_target
    return loss

def evaluate(model, dataloader, device, with_source, de_transform_label, ctx, prefix):
    model.eval()

    label_tensor, label_pred_tensor = [], [] # store normalized prediction & gt in tensor

    with torch.no_grad():
        for data, location, label in dataloader:
            data = data.to(device, non_blocking=True)
            location = location.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            label_tensor.append(label)

            # 是否使用震源频率、水平位置数据
            if with_source == 1:
                source = torch.cat([location], dim=1)
                pred = model(data, source)
            else:
                pred = model(data)

            label_pred_tensor.append(pred)

    label_t, pred_t = torch.cat(label_tensor), torch.cat(label_pred_tensor)

    # 可视化展示
    sample_label, sample_pred = label_tensor[3], label_pred_tensor[3]
    sample_label_np = T.tonumpy_denormalize(sample_label, ctx['label_min'], ctx['label_max'], exp=False)
    sample_pred_np = T.tonumpy_denormalize(sample_pred, ctx['label_min'], ctx['label_max'], exp=False)
    plot_velocity(sample_pred_np[0][0], sample_label_np[0][0], os.path.join('./test_vis_result', prefix, 'velocity.png'))
    if prefix == 'base':
        p = 'Original DeepONet'
    else:
        p = 'Inversion-DeepONet(ours)'
    print(f"---------{p}---------")
    value = torch.mean(l2_relative_loss(label_t, pred_t))
    print(f'L2 relative error: {value}')
    percent = (1 - value.item()) * 100
    print(f'Accuracy: {percent:.2f}%')
    return percent


def run(args):

    torch.backends.cudnn.benchmark = True

    print(args)

    with open('dataset_config.json') as f:
        try:
            ctx = json.load(f)[args.dataset]
        except KeyError:
            print('Unsupported dataset.')
            sys.exit()

    ctx['file_size'] = 500     # 一个.npy文件内有500条数据
    # 地震观测数据归一化为[-1, 1]，归一化前取值范围为[ctx['data_min'], ctx['data_max']]
    transform_data = Compose([
        T.LogTransform(k=args.k),
        T.MinMaxNormalize(T.log_transform(ctx['data_min'], k=args.k), T.log_transform(ctx['data_max'], k=1))
    ])
    # 震源水平位置归一化，归一化前取值范围为[0, 700]
    transform_location = Compose([
        T.MinMaxNormalize(0, 700)
    ])
    # 速度图归一化，归一化前取值范围为[ctx['label_min'], ctx['label_max']]
    transform_label = Compose([
        T.MinMaxNormalize(ctx['label_min'], ctx['label_max'])
    ])
    # 归一化的速度图最终需要转换为真实值
    de_transform_label = Compose([
        T.MinMaxDeNormalize(ctx['label_min'], ctx['label_max'])  # 所选velocity model的最大值最小值
    ])


    print('Loading validation data')
    dataset_valid = LDataset(
        args.val_anno,  # 测试数据集路径
        preload=True,
        sample_ratio=1,
        file_size=ctx['file_size'],
        transform_data=transform_data,
        transform_source=transform_location,
        transform_label=transform_label,
    )

    valid_sampler = SequentialSampler(dataset_valid)

    dataloader_valid = torch.utils.data.DataLoader(
        dataset_valid, batch_size=args.batch_size,
        sampler=valid_sampler, num_workers=args.workers,
        pin_memory=True, collate_fn=default_collate)

    print('Creating model')
    if args.model not in network.model_dict:
        print('Unsupported model.')
        sys.exit()
    model_base = network.model_dict['DeepONet']().to(args.device)
    model_inversion_deeponet = network.model_dict['InversionDeepOnet']().to(args.device)


    if args.resume_base:
        print("Loading Original DeepONet checkpoint path: " + args.resume_base)
        checkpoint = torch.load(args.resume_base, map_location='cpu')
        model_base.load_state_dict(network.replace_legacy(checkpoint['model']))
        print('Loaded Original DeepONet checkpoint.')

    if args.resume_our:
        print("Loading Inversion-DeepONet(ours) checkpoint path: " + args.resume_our)
        checkpoint = torch.load(args.resume_our, map_location='cpu')
        model_inversion_deeponet.load_state_dict(network.replace_legacy(checkpoint['model']))
        print('Loaded Inversion-DeepONet checkpoint.')

    print('Start testing')
    p1 = evaluate(model_base, dataloader_valid, args.device, 0,
                  de_transform_label, ctx, prefix='base')
    p2 = evaluate(model_inversion_deeponet, dataloader_valid, args.device, 1,
                  de_transform_label, ctx, prefix='our')
    print(f"Accuracy improvement: {abs(p1 - p2) / p1 * 100:.2f}%")
    print("Visualization results are saved at: ./test_vis_result")


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='FCN Testing')
    parser.add_argument('-d', '--device', default='cuda', help='device')
    parser.add_argument('-ds', '--dataset', default='flatvel-b-L', type=str, help='dataset name')
    parser.add_argument('-fs', '--file-size', default=None, type=int, help='number of samples in each npy file')

    # Path related
    parser.add_argument('-ap', '--anno-path', default='split_files', help='annotation files location')
    parser.add_argument('-v', '--val_anno', default='flatvel_b_val_L.txt', help='name of val anno')

    # Model related
    parser.add_argument('-m', '--model', default='InversionDeepOnet', type=str, help='inverse model name')   # 自己定义的模型名

    # Test related
    parser.add_argument('-b', '--batch_size', default=128, type=int)
    parser.add_argument('-j', '--workers', default=1, type=int, help='number of data loading workers (default: 16)')
    parser.add_argument('--k', default=1, type=float, help='k in log transformation')
    parser.add_argument('-rb', '--resume_base', default='./trained_models/base/testing/checkpoint.pth', help='resume from checkpoint')
    parser.add_argument('-ro', '--resume_our', default='./trained_models/our/testing/checkpoint.pth', help='resume from checkpoint')

    args = parser.parse_args()

    args.val_anno = os.path.join(args.anno_path, args.val_anno)  # 测试数据集的路径

    return args


if __name__ == '__main__':
    args = parse_args()
    start_time = default_timer()
    run(args)
    end_time = default_timer()
    print(f"Testing finished in {end_time - start_time:.2f} seconds")

