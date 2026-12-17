# Kernel report: kl-cross-entropy-loss

**9.01x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 9.01x |
| Speedup, first run | 9.32x (4.22 ms to 0.452 ms, your example inputs) |
| Attempts | 5 |
| SHA-256 of `kernel.py` | `7186fa2d410c902004dd92850df592ffc731795eefa44a62fef930e76c6a7dd4` |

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
| `_log_softmax` | 36% |
| `_softmax` | 19% |
| `sub` | 14% |
| `mul` | 13% |
| `xlogy` | 9% |
| `sum` | 6% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
