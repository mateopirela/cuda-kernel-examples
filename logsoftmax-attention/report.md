# Kernel report: logsoftmax-attention

**2.89x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 2.89x |
| Speedup, first run | 2.93x (1.34 ms to 0.458 ms, your example inputs) |
| Attempts | 5 |
| SHA-256 of `kernel.py` | `8f7fefa99cf87ae096911090ecbf038493c8b9d80725e7b608678d936b0f385b` |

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
| `_log_softmax` | 25% |
| `addmm` | 19% |
| `bmm` | 17% |
| `clone` | 11% |
| `view` | 8% |
| `transpose` | 4% |
| `add` | 3% |
| `_softmax` | 3% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
