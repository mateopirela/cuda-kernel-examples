"""Compares a kernel with the original PyTorch module: same output, and how long each one takes.

    python check.py rmsnorm-upsample
"""
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_device(values, device):
    return [v.to(device) if isinstance(v, torch.Tensor) else v for v in values]


def as_list(output):
    return list(output) if isinstance(output, (tuple, list)) else [output]


def same(expected, actual):
    expected, actual = as_list(expected), as_list(actual)
    return len(expected) == len(actual) and all(
        a.shape == b.shape and torch.allclose(a.double(), b.double(), rtol=1e-4, atol=1e-5) for a, b in zip(expected, actual))


def milliseconds(model, inputs, device, warmup=10, runs=50):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    times = []
    for step in range(warmup + runs):
        sync()
        start = time.perf_counter()
        model(*inputs)
        sync()
        if step >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


@torch.no_grad()
def check(folder, device="cuda", seeds=(11, 12, 13)):
    original, kernel = load(folder / "original.py"), load(folder / "kernel.py")
    torch.manual_seed(0)
    arguments = original.get_init_inputs()
    before = original.Model(*arguments).to(device).eval()
    after = kernel.ModelNew(*arguments).to(device).eval()
    after.load_state_dict(before.state_dict())
    for seed in seeds:
        torch.manual_seed(seed)
        inputs = to_device(original.get_inputs(), device)
        if not same(before(*inputs), after(*inputs)):
            print(f"seed {seed}: the outputs differ")
            return False
    print(f"same output on {len(seeds)} random inputs")
    slow, fast = milliseconds(before, inputs, device), milliseconds(after, inputs, device)
    print(f"PyTorch {slow:.3f} ms, kernel {fast:.3f} ms, {slow / fast:.2f}x")
    return True


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    names = sorted(p.parent.name for p in here.glob("*/kernel.py"))
    if len(sys.argv) != 2 or sys.argv[1] not in names:
        sys.exit("usage: python check.py <example>\nexamples: " + ", ".join(names))
    if not torch.cuda.is_available():
        sys.exit("no NVIDIA GPU found")
    sys.exit(0 if check(here / sys.argv[1]) else 1)
