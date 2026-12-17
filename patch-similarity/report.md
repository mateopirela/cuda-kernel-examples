# Kernel report: patch-similarity

**14.70x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 14.70x |
| Speedup, first run | 14.79x (2.94 ms to 0.199 ms, your example inputs) |
| Attempts | 10 |
| SHA-256 of `kernel.py` | `b865054ad94d71a1f17fcaa93d67bb06dfe575acdb67a6fbc8aa6acc1fbe1cac` |

## What was checked

- Same output as your module on random inputs from six seeds, three of them used only for the final confirmation.
- Same output with other batch sizes, when your module accepts them.
- Tolerance: relative 1e-4, absolute 1e-5.
- The kernel compiles in under 5 minutes and has no try/except that could hide a failure.

## What to know

- The baseline is PyTorch in its default mode. It was not compared with `torch.compile`.
- Speed was measured on one GPU model. It can differ on another.
- Only inference was checked, not training.

## Where your module spent its time

| Operation | Share |
|---|---|
| `div` | 25% |
| `im2col` | 22% |
| `linalg_vector_norm` | 16% |
| `mul` | 16% |
| `sum` | 10% |
| `clamp_min_` | 5% |
| `clone` | 3% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
