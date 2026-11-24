# Tests of the multi-foveal Foveator, model and predictor

These tests check that `segment_those_things/adaptive_multi_foveation.py` follows the
agreed specification of the tokenization (field, quadtree, extraction, validity and reconstruction),
that `model.py` (`SegmentThoseThings`) and `predictor.py` follow the agreed architecture, and that the
training-side batch preparation (`training/batching.py`) agrees with the predictor. They
need **no checkpoint, trained weights, training or private data**: only `torch`, `numpy` and `pytest`.
The model tests use random weights and say nothing about segmentation quality.

```bash
python -m pytest segment_those_things -v                              # everything, from the workspace root
python -m pytest segment_those_things/tests/test_adaptive_multi_foveation.py -k notebook_regression   # one group
python -m pytest segment_those_things/tests/test_model.py             # model only
python -m pytest segment_those_things/tests/test_predictor.py         # predictor only
python -m pytest segment_those_things/training/code/tests                  # training-side batching only
```

Current result on CPU: 237 passed, 15 skipped (Foveator 179 passed and 15 skipped, model 41,
predictor 10, training-side batching 7). The skipped tests are the CUDA variants of the
Foveator, which are skipped automatically when CUDA is not available; they have not been
executed yet and should be run on a machine with a GPU. The model and predictor tests run
on CPU only and have not been run on CUDA.

`conftest.py` (in `tests/` and in `training/tests/`) imports `numpy` before `torch` (on some
Anaconda/Windows setups the opposite order aborts the process with `OMP: Error #15`) and makes
the package importable from any working directory. `tests/helpers.py` holds what the model,
predictor and training-side tests share: the small model, the tolerances and the comparison of
valid outputs.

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
- **Notebook regression.** The 12 configurations of `experiments/experiments.ipynb`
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

## What is tested (model, predictor, training-side batching)

All comparisons use the same model and the same weights in `eval()` under `no_grad`, with
random weights. Most model tests use a small configuration (same structure as the builders,
narrower); the production builders are tested separately.

### Model (`tests/test_model.py`)
- **Shapes and variable lengths.** Outputs `[B, K, 3, N, 16, 16]` and `[B, K, 3]`, finite, for
  several `(B, N, K)` (including `N = K = 1`) on the *same* model instance. No parameter shape
  depends on `N` or `K`, nothing is created in `forward`, the two positional encoders are
  `MLPBlock`s, and `N = 171, 172, 173` are all accepted (the old `N == 172` check is gone).
- **Query roles.** Through forward hooks: the queries are the base `[IoU, mask1, mask2, mask3]`
  plus the prompt embedding, grouped by prompt; the context is a single `[B, N + 1, C]` (no `K`
  axis); `V_Q` is `V_P` repeated per group and `V_C` ends with `True` for the register; role 0
  feeds the IoU head and roles 1..3 the three mask heads (`MultiMLP` keeps width 3).
- **Conditioning is differentiable** towards the base queries and the Prompt Encoder.
- **Token equivariance.** Permuting tokens, geometry and validity together permutes the logits
  on the `N` axis and leaves the IoU scores unchanged (float64 and float32).
- **Prompt equivariance.** Permuting prompts and validity, with tokens and geometry fixed,
  permutes logits and scores on the `K` axis (float64 and float32).
- **Isolation of invalid tokens.** Random large values in content and geometry only where
  `V_T = False` leave valid logits and the scores of valid prompts unchanged. The counterpart
  checks that changing a *valid* token does change the output.
- **Isolation of invalid prompts.** Changing only the coordinates where `V_P = False` leaves valid
  predictions unchanged. Changing another *valid* prompt is allowed to change them (the
  interaction is intended); a sanity test checks that it does, it is not an invariance.
- **Input validation.** 18 invalid inputs are rejected (rank, channels, patch size, mismatched
  `B`/`N`/`K`, non-boolean masks, mixed dtypes, integer prompts, NaN / inf, an image without
  valid prompts, `K = 0`); NaN in padded rows is rejected too.
- **The three new MLPs.** Shapes `3-128-128-E`, `3-128-128-256`, `2-128-128-256`, GELU after the two
  hidden layers, linear output; the parameters are independent (changing one module leaves the
  others untouched, even where the shapes coincide).
- **Production builders B / L / H.** Configuration (dimensions, depth, heads, ReLU in blocks and
  neck, no final LayerNorm, decoder with 8 heads, downsampling 2, MLP 2048, upscaling
  `[2, 4, 8, 8]` with LayerNorm2d + GELU and a last GELU-only stage, grouped `MultiMLP`, IoU
  head) and a real forward on a padded batch of 2 images (`N = 12`, `K = 3`) for all three.

### Predictor (`tests/test_predictor.py`)
- Output shapes and finiteness for one and several prompts; no gradient is tracked.
- Geometry and normalized prompts recomputed here with the explicit formulas, independently of
  the predictor, give the same logits and scores when fed to the same model.
- Prompts as list or tensor, and images as uint8 or float in [0, 1], agree.
- A selected candidate (argmax IoU) is reconstructed with the returned leaves and metadata at the
  original resolution.
- Invalid prompts (none, outside the image, NaN) and invalid images (wrong layout or channels) are
  rejected.

### Training-side batching (`training/tests/test_batching.py`)
Real Foveator, three prompts on a padded 600x400 image and one on a 256x384 image.
- Geometry and prompts use the padded size of each image, and the padding offset is applied once.
- `collate` pads `N` and `K` separately; `V_T` is the Foveator validity AND the presence of the
  leaf before the batch padding; padded rows are finite (geometry `(0, 0, 0)`); leaves and metadata
  are kept per image.
- Selection by predicted IoU on the candidate axis and reconstruction at the original resolution,
  matching a direct `Foveator.reconstruct`.
- Isolation checked on real data separately for leaves of pure spatial padding, for rows added
  by the batch, and for padded prompts.
- A batch gives the same predictions as each image alone.
- Permuting tokens *and* leaves gives the same reconstructed maps.
- The predictor gives, for one image, what the training-side pipeline gives for a batch of one
  (the two prepare their inputs with no shared code).

## Numerical tolerances

The Foveator tolerances apply only to pixel values, never to the partition, which is compared exactly.

| Where | Tolerance | Why |
|---|---|---|
| Pyramid vs direct area average | 1e-6 | values in [0, 1]; a few float32 roundings per level (eps ~ 6e-8) |
| Pooled padding after normalization | 1e-5 | the mean of four equal float32 values may differ by a few ulps; native padding is exactly 0 |
| Model outputs, float64 | 1e-9 | compared outputs differ only by summation order in the attentions (permutations, different padded lengths) |
| Model and predictor outputs, float32 | 1e-4 | same reason at single precision through a 2 + 2 block network |

The model tolerances are absolute, scaled by the largest reference magnitude when it exceeds 1 (`tests/helpers.py`).

## What these tests do not cover

- CUDA execution (skipped here, see above).
- Training itself (losses, datasets, prompt sampling) is not implemented, so it is not tested. The STT weight loading and the selective freezing are covered by `training/tests/test_stt_weights.py`.
- Segmentation quality: the weights are random. The tests check plumbing, masking and invariances.
- `demo.py` (interactive and `--prompts` modes) and the full-size B / L / H forwards on large inputs.
- Performance: not measured by the suite.
- The notebook is a source of expected numbers, not something executed by the suite.
