# Tests of the multi-foveal Foveator

These tests check that `segment_those_things/adaptive_multi_foveation.py` follows the
agreed specification of the tokenization (field, quadtree, extraction, validity and reconstruction). They
need **no checkpoint, model, training or private data**: only `torch`, `numpy` and `pytest`.

```bash
python -m pytest segment_those_things/tests -v        # from the workspace root
python -m pytest segment_those_things/tests -k notebook_regression   # one group
```

Current result on CPU: 179 passed, 15 skipped. The skipped tests are the CUDA variants,
which are skipped automatically when CUDA is not available; they have not been executed
yet and should be run on a machine with a GPU.

`conftest.py` imports `numpy` before `torch` (on some Anaconda/Windows setups the opposite
order aborts the process with `OMP: Error #15`) and makes the package importable from any
working directory.

## What is tested

### Preprocessing and padding
- `L`, `k(L)`, `S_global`, `Wp`, `Hp` and the symmetric padding, including odd padding
  (the extra pixel goes to the right / bottom), no padding, and a 1x1 image.
- `k(L)` equals `max(3, ceil(log2(0.1 L / 16)))` for every `L` from 1 to 12000, and changes
  exactly at the powers of two.
- `L` and `Rf` come from the original size, not from the padded one.
- Prompts are translated by `(Pleft, Ptop)`, never rescaled.
- uint8 images are divided by 255; float images must already be in [0, 1] and are not
  rescaled. The padding is the unquantized ImageNet mean.
- Invalid images are rejected: wrong layout or channels, wrong dtype, values outside [0, 1],
  NaN, inf, empty images.

### Resolution field
- `d = Rn` belongs to the native disc, with the value just above it checked on the other
  side; `d = Rf`, and `Rf < Rn` and `Rf = Rn` (no division by `Rf - Rn`).
- Round-half-down quantization, and the thresholds `a * sqrt(2)` between adjacent scales,
  checked immediately below and above.
- The discrete field only takes admissible values and is non-decreasing in the distance.

### Quadtree
- **Dense reference.** The leaves (not only their count) are compared, in order, with an
  explicit reference that builds the dense per-pixel field and takes the minimum over *all*
  the pixels of every cell: 54 randomized cases (integer and fractional prompts, 1 to 4
  prompts, several `rho`, corners, cell borders, coincident prompts) plus 150-prompt cases.
- **Partition invariants.** Full coverage and no overlap checked pixel by pixel (the area
  alone is not enough), allowed sides, alignment `x % side == y % side == 0`,
  `sum(side^2) = Wp * Hp`, `N = N0 + 3 * splits`, `N0 <= N <= Wp * Hp / 256`.
- A hand-written tree with the expected leaf list, which fixes the visit order (raster
  roots, DFS TL, TR, BL, BR).
- Cell minimum over integer pixels, not over a continuous domain (prompt on and between pixels).
- Roots without prompts are refined too; adding prompts never removes tokens.
- Determinism, and no state kept between calls with different image sizes.
- **Notebook regression.** The 12 configurations of `experiments/experiments_en.ipynb`
  (cell 134: two images, one and two prompts, `rho` 0.2 / 0.1 / 0.05) give the same number
  of leaves per side and the same leaves as the notebook pipeline. Only the image sizes,
  prompts and the output table are used; the notebook itself is not executed.

### Prompt handling
- Lists, tuples and tensors (int64, float32, float64) give the same leaves; Python numbers
  keep float64 precision (a prompt such as 31.9999999 must not become 32.0 and change the
  partition), while tensors keep the precision they come with.
- Invalid prompts are rejected: empty, wrong shape, NaN, inf, outside the image, boolean,
  strings, ragged lists. Invalid image sizes and constructor arguments too.

### Token extraction
- Leaves of side 16 are the source pixels (padded image, and uint8 / 255 inside the image).
- The pyramid matches the direct area average of every leaf (tolerance 1e-6, see below);
  tokens are float32 and keep their fractional part (no truncation as in the integer STT
  pipeline).
- Extraction follows the order of the leaves; an empty list of leaves is accepted.
- Invalid leaves (wrong side, not aligned, outside the image, wrong dtype or shape) and
  invalid padded images are rejected.
- The `float32` contract holds even if the default dtype is set to `float64`.

### Padding and normalization
- Pure-padding native tokens are exactly zero after `(tokens - mean) / std`; pooled padding
  is below 1e-5 (a few float32 ulps). Leaves with real pixels are not zero.

### Spatial validity
- Inner, mixed (even with a single real pixel), outer and border leaves, with half-open
  intervals; random cases are compared with a per-pixel `any()`.
- Leaves made only of padding stay in the sequence, flagged `False` (never removed).

### Reconstruction
- Synthetic, distinguishable tokens (each token has its own offset, negative values
  included) rebuild exactly what a per-pixel lookup expects, for `C` = 1, 3, 5 and dtypes
  float32, float64, int64. No sigmoid, threshold, normalization or clamp is applied.
- Output shape `[C, H, W]` at the original size, dtype and device of the tokens; a joint
  permutation of tokens and leaves changes nothing; the STT name
  `generate_foveated_visualization` is an alias of `reconstruct`.
- Round trip on a real-shaped image: pixels covered by native leaves are reproduced exactly.
- Misaligned inputs (wrong number of tokens, wrong token size, leaves outside the domain)
  are rejected.

### Output contract
- `forward` returns `tokens [N,3,16,16]` float32, `leaves [N,3]` int64, `valid_mask [N]`
  bool and the metadata, aligned index by index, and equals the composition of the public
  steps. The geometry needed by the future positional encoder is well defined.

## Numerical tolerances

Tolerances apply only to pixel values, never to the partition, which is compared exactly.

| Where | Tolerance | Why |
|---|---|---|
| Pyramid vs direct area average | 1e-6 | values in [0, 1]; a few float32 roundings per level (eps ~ 6e-8) |
| Pooled padding after normalization | 1e-5 | the mean of four equal float32 values may differ by a few ulps; native padding is exactly 0 |

## What these tests do not cover

- CUDA execution (skipped here, see above).
- The model, predictor, training, loss and `collate_fn`: out of scope for the Foveator.
- Performance: not measured by the suite.
- The notebook is a source of expected numbers, not something executed by the suite.
