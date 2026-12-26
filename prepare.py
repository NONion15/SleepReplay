"""Verify CIFAR-10, split by original row ID and cache fixed visual features."""
import hashlib
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

CLASSES = "cat dog automobile truck bird airplane deer horse frog ship".split()
LABELS = [3, 5, 1, 9, 2, 0, 4, 7, 6, 8]
SPLIT_SEED = 20261226


def download(name, url, digest, algorithm):
    path = Path(name)
    if not path.exists():
        subprocess.run(['curl', '-fLsS', '--retry', '3', url, '-o', name+'.part'], check=True)
        Path(name+'.part').rename(path)
    if hashlib.new(algorithm, path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Invalid checksum for {name}')
    return path


def read_data():
    path = download('dataset.tar.gz', 'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz',
                    'c32a1d4ab5d03f1284b67883e8d87530', 'md5')
    with tarfile.open(path) as tar:
        rows = [np.frombuffer(tar.extractfile('cifar-10-batches-bin/'+name+'.bin').read(),
                              dtype=np.uint8).reshape(10000, 3073)
                for name in [f'data_batch_{i}' for i in range(1, 6)]+['test_batch']]
    return np.concatenate(rows)


def prepare():
    rows = read_data()
    rng = np.random.default_rng(SPLIT_SEED)
    ids = np.stack([rng.permutation(np.flatnonzero(rows[:50000, 0] == c))[:1000]
                    for c in LABELS])
    index = np.r_[ids[:, :800].flatten(), ids[:, 800:].flatten(), np.arange(50000, 60000)]
    assert len(np.unique(index)) == len(index) == 20000
    y = np.argsort(LABELS)[rows[index, 0]]
    images = rows[index, 1:].reshape(-1, 3, 32, 32)
    weights = 'mobilenet_v3_small-047dcff4.pth'
    download(weights, 'https://download.pytorch.org/models/'+weights,
             '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f', 'sha256')
    torch.set_num_threads(4)
    net = mobilenet_v3_small()
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    net.eval()
    mean = torch.tensor([.485, .456, .406]).view(1,3,1,1)
    std = torch.tensor([.229, .224, .225]).view(1,3,1,1)
    with torch.inference_mode():
        features = []
        for batch in torch.from_numpy(images).split(128):
            x = F.interpolate(batch.float()/255, size=96, mode='bilinear', align_corners=False)
            z = net.avgpool(net.features((x-mean)/std)).flatten(1)
            features.append(F.normalize(z))
    np.savez('features.npz', x=torch.cat(features).numpy(), y=y, ids=index, images=images)
    print('Saved 8000 train, 2000 validation and 10000 test features')


if __name__ == '__main__':
    prepare()
