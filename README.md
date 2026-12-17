# CUDA kernel examples

Eight PyTorch modules and the CUDA kernels that replace them. An AI agent wrote the kernels and nobody edited them afterwards. The modules come from a public benchmark.

| Module | PyTorch | Kernel | Speedup |
|---|---|---|---|
| [Patch similarity between two images](patch-similarity/) | 2.94 ms | 0.199 ms | 14.7x |
| [Positive values above the diagonal](positive-upper-triangle/) | 3.50 ms | 0.292 ms | 11.0x |
| [KL divergence plus cross-entropy](kl-cross-entropy-loss/) | 4.22 ms | 0.452 ms | 9.0x |
| [Stack, scatter and sigmoid](stack-scatter-sigmoid/) | 6.02 ms | 1.16 ms | 5.2x |
| [Batch norm and two 3D poolings](batchnorm-3d-pooling/) | 9.35 ms | 2.47 ms | 3.8x |
| [RMS norm and bilinear upsampling](rmsnorm-upsample/) | 15.3 ms | 4.23 ms | 3.6x |
| [Log-softmax and multi-head attention](logsoftmax-attention/) | 1.34 ms | 0.458 ms | 2.9x |
| [Embedding, concat and group norm](embedding-groupnorm/) | 3.39 ms | 1.19 ms | 2.8x |

Times are from the first measurement. The speedup is the lower of two measurements, so it can be a little below the ratio of the two times. GPU: NVIDIA L40S.

`index.html` shows the same examples as a page.

## What is in each folder

- `original.py`: the PyTorch module.
- `kernel.py`: the kernel, with a `ModelNew` class that takes the same arguments and weights.
- `report.md`: the report that comes with a delivered kernel.

## The examples

### [Patch similarity between two images](patch-similarity/)

Cuts both images into overlapping 3 x 3 patches and measures how similar they are. Input: two batches of 16 images, 3 x 512 x 512.

PyTorch first copies every patch of both images into new tensors. The kernel reads the pixels straight from the images and never builds the patches.

Limit: takes float32 inputs only.

### [Positive values above the diagonal](positive-upper-triangle/)

Pads each image by reflection, keeps the upper triangle and returns the positive values in order. Input: 16 images, 3 x 1024 x 1024.

PyTorch does this in four steps over full tensors. The kernel does it in one pass and skips everything below the diagonal.

Limit: reserves memory for the largest possible result, then returns the part that was used.

### [KL divergence plus cross-entropy](kl-cross-entropy-loss/)

Computes two losses over the same predictions and combines them into one number. Input: 128 x 500 classes x 512 positions.

Both losses need a softmax over the classes. The kernel reads the predictions and the targets once and gets both losses from that single pass.

Limit: returns the loss value without gradients, so it serves evaluation and not training.

### [Stack, scatter and sigmoid](stack-scatter-sigmoid/)

Makes four copies of the input, overwrites some values in each copy and applies a sigmoid. Input: 512 x 64 x 32 x 32, stacked 4 times.

The kernel computes the sigmoid of each input value once and reuses it in the four copies. It writes only the final tensor.

Limit: needs PyTorch tensors in float32 and int64 indices.

### [Batch norm and two 3D poolings](batchnorm-3d-pooling/)

Normalizes a batch of volumes, then applies max pooling and average pooling. Input: 512 volumes, 3 x 64 x 64 x 64.

Each output value is computed directly from the input voxels it depends on, so the two intermediate volumes are never written to memory.

Limit: the fast version covers 2 x 2 x 2 windows with stride 2 and padding 1. Other sizes run on a general version that we did not test.

### [RMS norm and bilinear upsampling](rmsnorm-upsample/)

Normalizes each row of the feature maps, subtracts a constant and doubles the resolution. Input: 512 x 64 feature maps of 64 x 64.

Each normalized map stays in the GPU's on-chip memory, and the upsampling reads it from there.

Limit: large feature maps do not fit in on-chip memory and would need another version.

### [Log-softmax and multi-head attention](logsoftmax-attention/)

Applies a log-softmax and then a standard PyTorch multi-head attention layer. Input: sequences of 32, batch of 1024, 128 dimensions, 4 heads.

Each head's attention is computed entirely in on-chip memory. The projections still use PyTorch's matrix product.

Limit: written for short sequences. PyTorch was timed with the layer's default call, which also returns the attention weights; with need_weights=False the gap may be smaller, and we have not measured it.

### [Embedding, concat and group norm](embedding-groupnorm/)

Looks up token embeddings, joins them to other features and applies a group norm. Input: 256 sequences of 2048 tokens.

The kernel reads the embeddings and the features where they are and writes the normalized result, without building the joined tensor first.

Limit: the fast version needs feature sizes that are multiples of 4. Other sizes run on a general version that we did not test.

## What we checked

- Selection: we picked these eight to show different kinds of work. Other modules gain less, and some get no kernel. LSTMs, for example, already run on NVIDIA's own library and leave little to gain.
- Output: same result as the original on six sets of random inputs. Three of them are new data that the agent never saw. Tolerance: relative 1e-4, absolute 1e-5.
- Batch size: same result with other batch sizes.
- Speed: timed twice on an NVIDIA L40S against PyTorch in its default mode. We show the lower of the two speedups.
- Build: compiles in under five minutes, with no try/except that could hide a failure.
- Not covered: we have not compared against torch.compile, other GPUs or training. These are public benchmark modules; no customer model is included.

## Run it yourself

You need an NVIDIA GPU, PyTorch with CUDA, `nvcc` and `ninja`. The first run compiles the kernel.

```bash
python check.py rmsnorm-upsample
```

It compares both outputs on new random inputs and times both versions.

## Source of the modules

The `original.py` files come from [CUDA-Agent-Ops-6K](https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K) by BytedTsinghua-SIA, published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their code is unchanged.
