# Kernel report: stack-scatter-sigmoid

**5.57x faster than PyTorch** on NVIDIA L40S.

| | |
|---|---|
| Speedup, confirmation run | 5.57x |
| Speedup, first run | 5.20x (6.02 ms to 1.16 ms, your example inputs) |
| Attempts | 5 |
| SHA-256 of `kernel.py` | `90b434a4c17c5ad29231d956c114fe355d75644819324ec526cea740783bb1c4` |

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
| `scatter` | 42% |
| `stack` | 29% |
| `sigmoid` | 28% |

## How to use it

`kernel.py` defines `ModelNew`, with the same constructor and state dict as your `Model`:

```python
new = ModelNew(*get_init_inputs()).cuda().eval()
new.load_state_dict(model.state_dict())
```

The first import compiles the extension. It needs `nvcc` and `ninja`.
