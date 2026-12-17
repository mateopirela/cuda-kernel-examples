# Kernel report: batchnorm-3d-pooling

**3.82x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 3.82x |
| Speedup, first run | 3.79x (9.35 ms to 2.47 ms, your example inputs) |
| Attempts | 4 |
| SHA-256 of `kernel.py` | `b5a362c3e3b39eca2a83991ab4a145d3b96480208ca805c82493ce45973765f7` |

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
| `cudnn_batch_norm` | 60% |
| `max_pool3d_with_indices` | 35% |
| `avg_pool3d` | 5% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
