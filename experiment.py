"""Run a validation pilot or the fixed, paired CIFAR-10 comparison."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from prepare import CLASSES

ARMS = ['sequential', 'current', 'reservoir', 'balanced']
SEEDS = [11, 22, 33, 44, 55]
K = 100
STEPS = 40


def store(previous, incoming, priority, y, n, balanced):
    # The K lowest independent random keys are a uniform sample without replacement.
    # Per-class quotas only shrink for existing labels as new pairs arrive.
    pool = np.r_[previous, incoming]
    ranked = pool[np.argsort(priority[pool])]
    if not balanced:
        return ranked[:K]
    return np.concatenate([ranked[y[ranked] == c][:K//n + int(c < K%n)] for c in range(n)])


def run(x, labels, ids, test_ids, seed, arm):
    start = time.perf_counter()
    torch.manual_seed(seed)
    wake, memory, extra = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    priority = memory.random(8000)
    model = nn.Linear(x.shape[1], 10)
    opt = torch.optim.SGD(model.parameters(), lr=3.)
    y = torch.from_numpy(labels).long()
    buffer = np.array([], dtype=int)
    events = []
    updates = 0
    for n in range(2, 11, 2):
        incoming = np.flatnonzero((labels[:8000] >= n-2) & (labels[:8000] < n))
        seen = test_ids[labels[test_ids] < n]

        def step(batch):
            nonlocal updates
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[batch])[:, :n], y[batch]).backward()
            opt.step()
            updates += 1

        @torch.no_grad()
        def evaluate():
            pred = model(x[seen])[:, :n].argmax(1).numpy()
            hits = pred == labels[seen]
            scores = [float(hits[labels[seen] == c].mean()) for c in range(n)]
            return dict(scores=scores, accuracy=float(hits.mean()), updates=updates,
                        predictions=pred.tolist())

        for _ in range(4):
            for batch in wake.permutation(incoming).reshape(-1, 64):
                step(batch)
        before = evaluate()
        if arm in ('reservoir', 'balanced'):
            buffer = store(buffer, incoming, priority, labels, n, arm == 'balanced')
            assert len(set(buffer)) == K and max(buffer) < 8000 and max(labels[buffer]) < n
        if arm != 'sequential':
            source = incoming if arm == 'current' else buffer
            for batch in extra.choice(source, size=(STEPS, 64)):
                step(batch)
        after = evaluate()
        events.append(dict(before=before, after=after, buffer=ids[buffer].tolist(),
                           evaluation=ids[seen].tolist()))
    return dict(seed=seed, arm=arm, events=events, seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = np.load('features.npz')
    x, labels, ids = torch.from_numpy(data['x']), data['y'], data['ids']
    assert np.isfinite(x.numpy()).all() and len(set(ids)) == 20000
    assert max(ids[:10000]) < 50000 <= min(ids[10000:])
    assert np.all(np.bincount(labels[:8000]) == 800)
    test_ids = np.arange(10000, 20000) if args.final else np.arange(8000, 10000)
    runs = []
    for seed in SEEDS if args.final else [0]:
        for arm in ARMS:
            result = run(x, labels, ids, test_ids, seed, arm)
            runs.append(result)
            print(seed, arm, 'all seen %', [round(e['after']['accuracy']*100,1)
                                           for e in result['events']], flush=True)
        assert all(r['events'][0]['before'] == runs[-1]['events'][0]['before'] for r in runs[-4:])
    path = Path('results.json' if args.final else 'pilot.json')
    path.write_text(json.dumps(dict(classes=CLASSES, split='test' if args.final else 'validation',
                                    runs=runs)))


if __name__ == '__main__':
    main()
