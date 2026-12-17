# Kernel report: positive-upper-triangle

**11.00x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 11.00x |
| Speedup, first run | 11.99x (3.5 ms to 0.292 ms, your example inputs) |
| Attempts | 9 |
| SHA-256 of `kernel.py` | `db8c19d9c8d56d215b75f836d9ef07b6dcb86be0d442aae08df985520aace573` |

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
| `masked_select` | 57% |
| `reflection_pad2d` | 18% |
| `triu` | 13% |
| `gt` | 12% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
