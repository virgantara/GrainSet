#!/usr/bin/env python3
"""Isolated worker executing original OO4AL query_samples, not a reimplementation."""
import sys, random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import TensorDataset

REPO = Path(__file__).resolve().parents[1]/'external/OO4AL'
sys.path.insert(0, str(REPO))
from utils import selection_methods as author

if Path(author.__file__).resolve() != (REPO/'utils/selection_methods.py').resolve():
    raise RuntimeError('Wrong OO4AL selector imported')


def select(logits, count, seed, batch_size):
    random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
    # OO4AL expects images plus a backbone. The frozen GrainSet logits are the
    # already-computed backbone output. Identity forwards those exact logits.
    # Dummy targets are never ground truth. The author sampler sees only pool rows.
    data = TensorDataset(torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32)),
                         torch.full((len(logits),), -1, dtype=torch.long))
    subset = list(range(len(data)))
    args = SimpleNamespace(batch_size=batch_size, workers=0, class_num=8,
                           sampling_num=len(data), selected=count)
    print('[UPSTREAM OO4AL] executing', author.__file__, 'query_samples(rankedms)', flush=True)
    arg, flag = author.query_samples({'backbone': torch.nn.Identity()}, 'rankedms',
                                    data, subset, [], 0, args, 0)
    if flag != 1:
        raise RuntimeError(f'Unexpected OO4AL author selection flag: {flag}')
    order = np.asarray(arg, dtype=np.int64)
    # Author main.py flag==1: torch.tensor(subset)[arg][:args.selected].
    selected = torch.tensor(subset)[arg][:args.selected].numpy()
    return order, selected


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Original OO4AL RMS requires CUDA; no CPU fallback')
    if torch.cuda.device_count() < 1:
        raise RuntimeError('CUDA:0 unavailable')
    torch.cuda.set_device(0)
    if sys.argv[1] == '--preflight':
        x = np.random.default_rng(42).normal(size=(129,8)).astype(np.float32)
        order, selected = select(x, 13, 42, 32)
        assert np.array_equal(np.sort(order), np.arange(len(x))) and np.array_equal(selected, order[:13])
        print('[PASS] OO4AL original CUDA RMS preflight', torch.__version__, torch.version.cuda)
        return
    p = Path(sys.argv[1])
    with np.load(p/'input.npz', allow_pickle=False) as f:
        order, selected = select(f['logits'], int(f['count']), int(f['seed']), int(f['batch_size']))
    np.savez(p/'output.npz', order=order, selected=selected)

if __name__ == '__main__': main()
