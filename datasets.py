import random
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


ALIASES = {
    'isolate-close': 'isolate_close', 'isolate-open': 'isolate_open',
    '10-close': 'I', '10-open': 'O',
    'char-fenhe-close': 'he', 'char-fenhe-open': 'fen',
}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def index_images(root):
    """Index once for all splits. ZIP paths stay inside the archive."""
    root = Path(root)
    groups = defaultdict(list)

    def add(parts, path):
        if len(parts) < 2 or Path(parts[-1]).suffix.lower() not in EXTENSIONS:
            return
        island = None
        if len(parts) >= 3 and parts[-2].startswith('Island_'):
            match = re.match(r'Island_(\d+)', parts[-2])
            if not match:
                return
            island = int(match[1])
            name = parts[-3]
        else:
            name = parts[-2]
        if name != 'Noise_Ignored':
            groups[ALIASES.get(name, name)].append((island, path))

    if root.is_file():
        with ZipFile(root) as archive:
            for path in archive.namelist():
                add(path.split('/'), path)
    elif root.is_dir():
        for directory in root.iterdir():
            if not directory.is_dir() or directory.name.startswith('.'):
                continue
            for path in directory.iterdir():
                if path.is_file():
                    add((directory.name, path.name), str(path))
                elif path.name.startswith('Island_'):
                    for child in path.iterdir():
                        if child.is_file():
                            add((directory.name, path.name, child.name), str(child))
    else:
        raise FileNotFoundError(root)
    if not groups:
        raise ValueError(f'没有找到按类别存放的图片: {root}')
    return groups


def split_groups(paths, fraction, seed):
    # Only strip suffixes when the parent image exists.
    stems = {p: Path(p).stem for p in paths}
    names = set(stems.values())
    groups = defaultdict(list)
    for path, stem in stems.items():
        while True:
            parent = re.sub(r'_\d{1,3}$', '', stem)
            if parent == stem or parent not in names:
                break
            stem = parent
        groups[stem].append(path)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = min(len(keys) - 1, max(1, round(len(keys) * fraction))) if fraction else 0
    return ([p for key in keys[n:] for p in groups[key]],
            [p for key in keys[:n] for p in groups[key]])


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, n_classes, n_samples):
        self.pools = {c: np.flatnonzero(labels.numpy() == c) for c in labels.unique().tolist()}
        if not 2 <= n_classes <= len(self.pools) or n_samples < 2:
            raise ValueError('每批至少需要两类、每类至少两张，并且类别数不能超过训练类别总数')
        self.n_classes, self.n_samples = n_classes, n_samples
        self.steps = max(1, len(labels) // (n_classes * n_samples))

    def __len__(self):
        return self.steps

    def __iter__(self):
        pools = {c: np.random.permutation(v) for c, v in self.pools.items()}
        offsets = dict.fromkeys(pools, 0)
        for _ in range(self.steps):
            batch = []
            for c in np.random.choice(list(pools), self.n_classes, replace=False):
                pool = pools[c]
                if len(pool) < self.n_samples:
                    batch.extend(np.random.choice(pool, self.n_samples, replace=True))
                    continue
                start = offsets[c]
                if start + self.n_samples > len(pool):
                    np.random.shuffle(pool)
                    start = 0
                offsets[c] = start + self.n_samples
                batch.extend(pool[start:offsets[c]])
            yield batch


class StatusDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train',
                 exclude_classes=None, include_only_classes=None,
                 val_islands_dict=None, *, index=None, val_fraction=0.2, seed=42):
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.zipped = Path(root_dir).is_file()
        self.archive = None
        if index is None:
            index = index_images(root_dir)
        self.classes = sorted(c for c in index if c not in (exclude_classes or ())
                              and (not include_only_classes or c in include_only_classes))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.img_paths = []
        labels = []
        for c in self.classes:
            records = index[c]
            ids = (val_islands_dict or {}).get(c, [])
            paths = [p for island, p in records if island is None]
            if mode != 'all' and paths:
                paths = split_groups(paths, val_fraction, seed)[mode == 'val']
            paths.extend(p for island, p in records if island is not None
                         and (mode == 'all' or (island in ids) == (mode == 'val')))
            self.img_paths.extend(paths)
            labels.extend([self.class_to_idx[c]] * len(paths))
        self.labels = torch.tensor(labels, dtype=torch.long)
        print(f'[{mode}] {len(self)} 张图片，{len(self.classes)} 类')

    def __getstate__(self):
        return dict(self.__dict__, archive=None)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path = self.img_paths[idx]
        if self.zipped and self.archive is None:
            self.archive = ZipFile(self.root_dir)
        try:
            with (self.archive.open(path) if self.zipped else open(path, 'rb')) as stream:
                with Image.open(stream) as src:
                    image = src.convert('RGB')
        except Exception as exc:
            raise RuntimeError(f'无法读取图片: {path}') from exc
        return (self.transform(image) if self.transform else image), self.labels[idx].item()


# 兼容类
class SiameseStatusDataset(Dataset):
    def __init__(self, d): self.d = d

    def __getitem__(self, i): return self.d[i]

    def __len__(self): return len(self.d)


class TripletStatusDataset(Dataset):
    def __init__(self, d): self.d = d

    def __getitem__(self, i): return self.d[i]

    def __len__(self): return len(self.d)
