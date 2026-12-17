# Kernel report: rmsnorm-upsample

**3.61x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 3.61x |
| Speedup, first run | 3.60x (15.3 ms to 4.23 ms, your example inputs) |
| Attempts | 5 |
| SHA-256 of `kernel.py` | `37000dc8ecaf8473ed67108439c2fe0f944133d0822e8fef35f1ea0d25116ed0` |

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
| `upsample_bilinear2d` | 78% |
| `_fused_rms_norm` | 11% |
| `sub` | 11% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
