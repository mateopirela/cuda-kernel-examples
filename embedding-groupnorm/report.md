# Kernel report: embedding-groupnorm

**2.84x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 2.84x |
| Speedup, first run | 2.85x (3.39 ms to 1.19 ms, your example inputs) |
| Attempts | 8 |
| SHA-256 of `kernel.py` | `e83fc40c780043c0210fb2f13233c2fa4473ba402c60585e890e1352846264fc` |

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
| `native_group_norm` | 53% |
| `cat` | 38% |
| `embedding` | 9% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
