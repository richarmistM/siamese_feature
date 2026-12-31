import pickle
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from datasets import BalancedBatchSampler, StatusDataset, split_groups
from losses import OnlineTripletLoss
from trainer import validate


class TrainingTests(unittest.TestCase):
    def test_group_split(self):
        paths = ['a.jpg', 'a_0.jpg', 'a_1.jpg', 'b.jpg', 'b_0.jpg']
        train, val = split_groups(paths, 0.5, 42)
        self.assertEqual(set(train + val), set(paths))
        self.assertEqual(len({p[0] for p in val}), 1)
        self.assertEqual(len({p[0] for p in train}), 1)

    def test_zip_and_islands(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / 'images.zip'
            with ZipFile(archive, 'w') as z:
                for island in ('Island_1', 'Island_2', 'Noise_Ignored'):
                    path = root / 'isolate-close' / island / 'a.jpg'
                    path.parent.mkdir(parents=True)
                    Image.new('RGB', (10, 10)).save(path)
                    z.write(path, 'samples/' + path.relative_to(root).as_posix())
            for source in (root, archive):
                data = StatusDataset(source, mode='val', val_islands_dict={'isolate_close': [2]})
                self.assertEqual(len(data), 1)
                self.assertIn('Island_2', data.img_paths[0])
                self.assertEqual(data[0][0].size, (10, 10))
                self.assertEqual(pickle.loads(pickle.dumps(data))[0][1], 0)
                if data.archive:
                    data.archive.close()

    def test_exact_and_rare(self):
        labels = torch.tensor([0] + [1]*7)
        batches = list(BalancedBatchSampler(labels, 2, 2))
        self.assertEqual(len(batches), 2)
        for indices in batches:
            self.assertEqual(labels[indices].bincount().tolist(), [2, 2])

    def test_invalid_anchors(self):
        for labels in ([0, 1], [0, 0], [0]):
            features = torch.randn(len(labels), 8, requires_grad=True)
            loss = OnlineTripletLoss()(features, torch.tensor(labels))
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(features.grad.isfinite().all())

    def test_validation(self):
        data = torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2))
        loader = torch.utils.data.DataLoader(data, batch_size=2)
        loss, acc = validate(torch.nn.Identity(), OnlineTripletLoss(), loader, loader, 'cpu')
        self.assertEqual((loss, acc), (0., 100.))
