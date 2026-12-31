import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import StatusDataset, BalancedBatchSampler, index_images
from pathlib import Path
from copy import copy
import numpy as np
import random
from networks import EnhancedEmbeddingNet
from losses import OnlineTripletLoss
from metrics import BatchAccuracyMetric
from trainer import fit
import argparse
import os

from evaluator import evaluate_pair


def main():
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # 【配置区域】在此处指定你的验证集策略
    # ==========================================
    # 格式: '类别名': [岛屿ID, 岛屿ID...]
    # 这些指定的岛屿会变成验证集 (Validation Set)
    # 未指定的岛屿会自动变成训练集 (Training Set)
    # Noise_Ignored 文件夹会自动被排除

    VAL_ISLAND_CONFIG = {
        '0': [8],#红色
        '1': [5],#蓝色
        '2': [13],#数字屏
        '3': [14],#暗紫色
        '4': [4],#有噪点
        '5': [3],#特别黑
        '6': [7],#特别小
        '7': [10],#特别糊
        '8': [12],#泛光
        '9': [13],#特别诡异
        '-': [1],#泛光
        'I': [11],#
        'O': [4,6],#色调很怪，明暗相间
        'blank': [3],#
        'fen': [9],#
        'he': [3,7],#
        'IndicatorLight-Dark': [1,9],  #
        'IndicatorLight-Bright': [7,20]#
        # 其他没写的类别，如果没有 Island 结构或没指定，默认全部进入训练集(或者你可以留空)
    }

    root = Path(ROOT_DIR)
    archives = list(root.glob('*.zip'))
    default = root / 'strict_island_results'
    if not default.is_dir():
        default = archives[0] if len(archives) == 1 else root / 'datasets'

    parser = argparse.ArgumentParser(description='状态特征度量学习')
    parser.add_argument('--dataset-path', type=Path, default=default)
    parser.add_argument('--workers', type=int, default=2 if torch.cuda.is_available() else 0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-fraction', type=float, default=0.2)
    parser.add_argument('--no-pretrained', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--batch-size', type=int, default=64, help='批量大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.0002, help='学习率')
    parser.add_argument('--margin', type=float, default=1.0, help='损失函数边距')
    parser.add_argument('--model-type', type=str, choices=['siamese', 'triplet'], default='triplet', help='模型类型')
    parser.add_argument('--cuda', action=argparse.BooleanOptionalAction, default=torch.cuda.is_available(), help='是否使用GPU')
    parser.add_argument('--save-model', type=str, default=os.path.join(ROOT_DIR, 'saved_models', 'model_island.pth'),
                        help='模型保存路径')
    parser.add_argument('--resume', type=str, default=None, help='继续训练的模型路径')
    parser.add_argument('--test-only', action='store_true', help='跳过训练，直接测试')

    args = parser.parse_args()
    if args.batch_size < 4 or args.batch_size % 2 or not 0 <= args.val_fraction < 1:
        parser.error('batch-size 必须是至少 4 的偶数，val-fraction 应在 [0,1) 内')
    if args.epochs < 1 or args.workers < 0:
        parser.error('epochs 至少为 1，workers 不能为负数')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    index = index_images(args.dataset_path)
    print('数据源', args.dataset_path, {k: len(v) for k, v in index.items()})
    Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)

    # 定义成对的测试组 (用于最后阶段的 evaluator 测试)
    TEST_PAIRS = [
        ('isolate_close', 'isolate_open'),
        ('close', 'open')
    ]
    ALL_TEST_CLASSES = [cls for pair in TEST_PAIRS for cls in pair]

    # 数据预处理
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # ==========================================
    # 模式 1: 训练模式
    # ==========================================
    if not args.test_only:
        options = dict(index=index, exclude_classes=ALL_TEST_CLASSES,
                       val_islands_dict=VAL_ISLAND_CONFIG, val_fraction=args.val_fraction,
                       seed=args.seed)
        train_dataset = StatusDataset(args.dataset_path, transform_train, 'train', **options)
        val_dataset = StatusDataset(args.dataset_path, transform_test, 'val', **options)
        labels = train_dataset.labels.numpy()
        present = np.unique(labels)
        if len(present) < 2:
            parser.error('训练集至少需要两个类别')
        if args.check_data:
            for dataset in (train_dataset, val_dataset):
                for label in dataset.labels.unique():
                    dataset[int((dataset.labels == label).nonzero()[0, 0])]
            print('各类别抽样解码成功')
            return
        if args.model_type != 'triplet':
            parser.error('当前训练仅支持 triplet')
        n_classes = max(n for n in range(2, min(8, len(present), args.batch_size // 2) + 1)
                        if args.batch_size % n == 0)
        sampler = BalancedBatchSampler(train_dataset.labels, n_classes, args.batch_size // n_classes)
        loader_opts = dict(num_workers=args.workers, pin_memory=args.cuda,
                           persistent_workers=args.workers > 0)
        train_loader = DataLoader(train_dataset, batch_sampler=sampler, **loader_opts)
        # Use the same unaugmented gallery and query order on every epoch.
        gallery = copy(train_dataset)
        gallery.transform = transform_test
        rng = np.random.default_rng(args.seed)
        indices = np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:2000 // len(present)]
                                  for c in present])
        gallery_loader = DataLoader(torch.utils.data.Subset(gallery, indices),
                                    batch_size=args.batch_size, pin_memory=args.cuda)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                sampler=rng.permutation(len(val_dataset)).tolist(), **loader_opts)
        model = EnhancedEmbeddingNet(pretrained=not args.no_pretrained and not args.resume)
        loss_fn = OnlineTripletLoss(args.margin)
        if args.cuda:
            model = model.cuda()

        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        start_epoch = 0
        scaler_state = None
        best = -1.
        if args.resume:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            best = checkpoint.get('best_accuracy', -1.)
            scaler_state = checkpoint.get('scaler_state_dict')
            schedule = checkpoint.get('scheduler_state_dict', {})
            if schedule.get('T_max') == args.epochs:
                scheduler.load_state_dict(schedule)
            else:
                for group in optimizer.param_groups:
                    group.setdefault('initial_lr', args.lr)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.epochs, eta_min=1e-6, last_epoch=start_epoch - 1)
            del checkpoint

        fit(train_loader, val_loader, model, loss_fn, optimizer, scheduler,
            args.epochs, args.cuda, log_interval=10, metrics=[BatchAccuracyMetric()],
            start_epoch=start_epoch, gallery_loader=gallery_loader,
            save_path=Path(args.save_model), best=best, scaler_state=scaler_state)

    # ==========================================
    # 模式 2: 测试模式
    # ==========================================
    else:
        print(f"=== 进入测试模式 ===")


        if not os.path.exists(args.save_model):
            print(f"模型文件未找到: {args.save_model}")
            return

        for class_a, class_b in TEST_PAIRS:
            current_pair_list = [class_a, class_b]
            # 测试时 mode='all' 表示加载所有 island，因为我们是拿保存好的模型来跑分
            pair_dataset = StatusDataset(args.dataset_path, transform=transform_test, mode='all',
                                         include_only_classes=current_pair_list, index=index)

            if len(pair_dataset.classes) == 2:
                evaluate_pair(args.save_model, pair_dataset, class_a, class_b, args.cuda)
            else:
                print(f"警告: 数据集中未找到类别 {class_a} 或 {class_b} 的图片，跳过此组。")


if __name__ == '__main__':
    main()