"""Desktop inference using the same galleries as main.py and evaluator.py."""
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from datasets import index_images, split_groups
from evaluator import load_model_from_file

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'saved_models' / 'full50'
BEST = RUN / 'model.best.pth'
ZIP = ROOT / '孪生网络训练样本.zip'
MODES = ['仪表与字符 · 18 类', '刀闸状态 · 分合闸']
PAIR = ['isolate_close', 'isolate_open']
NAMES = dict(isolate_close='合闸', isolate_open='分闸', he='合', fen='分',
             **{'IndicatorLight-Bright':'指示灯亮','IndicatorLight-Dark':'指示灯暗'})


def name(c):
    return NAMES.get(c, c)


def build_paths():
    idx = index_images(ZIP)
    rng = np.random.default_rng(42)
    rows, demos = [[], []], [[], []]
    for c in sorted(set(idx) - {'open','close'}):
        paths = [p for _,p in idx[c]]
        if c in PAIR:
            query, refs = split_groups(paths, 100/len(paths), 42)
            m = 1
        else:
            train, query = split_groups(paths, .2, 42)
            refs = [train[i] for i in rng.permutation(len(train))[:111]]
            m = 0
        rows[m].extend((c, p) for p in refs)
        demos[m].extend((c, p) for p in query[:5])
    return rows, demos


class Engine:
    def __init__(self, path, progress=print):
        self.path = Path(path)
        self.cuda = torch.cuda.is_available()
        self.device = torch.cuda.get_device_name() if self.cuda else 'CPU'
        torch.set_num_threads(2)
        progress('加载模型权重…')
        self.model = load_model_from_file(self.path, self.cuda)
        self.tf = T.Compose([T.Resize((224,224)), T.ToTensor(),
                             T.Normalize([.485,.456,.406],[.229,.224,.225])])
        key = hashlib.sha256()
        with self.path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1<<20), b''):
                key.update(chunk)
        key.update(f'v1:{ZIP.stat().st_size}:{ZIP.stat().st_mtime_ns}'.encode())
        folder = ROOT / 'saved_models' / 'desktop_cache'
        folder.mkdir(exist_ok=True, parents=True)
        cache = folder / (key.hexdigest()+'.npz')
        progress('读取参考图库…')
        self.zip = ZipFile(ZIP)
        if not cache.exists():
            rows, demos = build_paths()
            arrays = {}
            for m, group in enumerate(rows):
                arrays[f'r{m}'] = np.array(group)
                arrays[f'd{m}'] = np.array(demos[m])
                parts = []
                for i in range(0,len(group),64):
                    progress(f'提取参考特征 · {m+1}/2   {i}/{len(group)}')
                    parts.append(self.encode([p for _,p in group[i:i+64]]).numpy())
                arrays[f'x{m}'] = np.concatenate(parts)
            import tempfile
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                np.savez(f, **arrays)
            Path(f.name).replace(cache)
        with np.load(cache, allow_pickle=False) as f:
            self.rows = [f[f'r{m}'].tolist() for m in range(2)]
            self.demos = [f[f'd{m}'].tolist() for m in range(2)]
            self.features = [torch.from_numpy(f[f'x{m}']) for m in range(2)]
        self.centers = torch.stack([self.features[1][[a==c for a,_ in self.rows[1]]].mean(0)
                                    for c in PAIR])
        self.coords = []
        for x in self.features:
            z = x-x.mean(0)
            self.coords.append((z @ torch.linalg.svd(z,full_matrices=False).Vh[:2].T).numpy())

    def read(self, path):
        return Path(path).read_bytes() if Path(path).is_absolute() else self.zip.read(path)

    @torch.inference_mode()
    def encode(self, paths):
        batch = []
        for p in paths:
            with Image.open(io.BytesIO(self.read(p))) as im:
                batch.append(self.tf(ImageOps.exif_transpose(im).convert('RGB')))
        x = torch.stack(batch)
        return self.model(x.cuda() if self.cuda else x).cpu()

    def predict(self, paths, mode):
        x = self.encode(paths)
        sims, ids = (x @ self.features[mode].T).topk(5)
        distances = ((x[:,None,:]-self.centers)**2).sum(2)
        results = []
        for i,p in enumerate(paths):
            near = [(*self.rows[mode][j], float(s)) for j,s in zip(ids[i],sims[i])]
            label = PAIR[int(distances[i].argmin())] if mode else near[0][0]
            results.append(dict(path=p,label=label,near=near,mode=mode,
                                distances=distances[i].tolist(),model=str(self.path)))
        return results


if __name__ == '__main__':
    e = Engine(BEST)
    for m in range(2):
        print(e.predict([e.demos[m][0][1]],m))
