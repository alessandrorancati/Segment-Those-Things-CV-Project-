"""
Tests of the multi-foveal quadtree Foveator. They need no checkpoint, model or dataset:

    python -m pytest segment_those_things/tests -v        (from the workspace root)

The quadtree is compared against an explicit reference that materializes the dense
per-pixel field (a port of the reference notebook, cells 103 / 126 / 91) and takes the
minimum over ALL the pixels of every cell.
"""

import dataclasses
import math

import numpy as np
import pytest
import torch

from segment_those_things.adaptive_multi_foveation import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FoveationOutput,
    Foveator,
    round_half_down,
)

DEVICES = ["cpu", "cuda"]


@pytest.fixture(params=DEVICES)
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(request.param)


# --------------------------------------------------------------------------- reference


def reference_field(metadata, padded_prompts, float32_distance=False):
    """Dense s_disc over the padded image (confirmed configuration: 16, Rn = 32)."""
    xs = np.arange(metadata.padded_width, dtype=np.float64)[None, :]
    ys = np.arange(metadata.padded_height, dtype=np.float64)[:, None]
    d = None
    for px, py in padded_prompts:
        if float32_distance:
            # Exactly what the notebook does: float32 hypot, later promoted to float64.
            dj = np.hypot(xs.astype(np.float32) - px, ys.astype(np.float32) - py)
        else:
            dj = np.sqrt((xs - px) ** 2 + (ys - py) ** 2)
        d = dj if d is None else np.minimum(d, dj)
    d = d.astype(np.float64)

    s_global, rf, sf = metadata.s_global, metadata.foveal_radius, metadata.foveal_scale
    sc = np.full(d.shape, float(s_global))
    if rf > 32:
        mid = (d > 32) & (d < rf)
        sc[mid] = 32.0 + (sf - 32.0) * (d[mid] - 32.0) / (rf - 32.0)
    sc[d <= 32] = 16.0
    return (16.0 * 2.0 ** np.ceil(np.log2(sc / 16.0) - 0.5)).astype(np.int64)


def reference_leaves(field, s_global):
    """Raster roots, recursive DFS in the order TL, TR, BL, BR, minimum over all pixels."""
    leaves = []
    num_splits = 0

    def visit(x, y, side):
        nonlocal num_splits
        if side > 16 and side > field[y : y + side, x : x + side].min():
            num_splits += 1
            half = side // 2
            visit(x, y, half)
            visit(x + half, y, half)
            visit(x, y + half, half)
            visit(x + half, y + half, half)
        else:
            leaves.append((x, y, side))

    for y in range(0, field.shape[0], s_global):
        for x in range(0, field.shape[1], s_global):
            visit(x, y, s_global)
    return leaves, num_splits


def padded(prompts, metadata):
    return [(x + metadata.pad_left, y + metadata.pad_top) for x, y in prompts]


def check_partition(leaves, metadata):
    """Coverage and disjointness are checked pixel by pixel, not only through the area."""
    arr = leaves.numpy()
    x, y, side = arr[:, 0], arr[:, 1], arr[:, 2]
    allowed = {16 * 2**j for j in range(metadata.k + 1)}
    assert set(side.tolist()) <= allowed
    assert (x % side == 0).all() and (y % side == 0).all()
    assert (x >= 0).all() and (y >= 0).all()
    assert (x + side <= metadata.padded_width).all()
    assert (y + side <= metadata.padded_height).all()
    cover = np.zeros((metadata.padded_height, metadata.padded_width), dtype=np.uint8)
    for xi, yi, si in arr.tolist():
        cover[yi : yi + si, xi : xi + si] += 1
    assert cover.min() == 1 and cover.max() == 1
    assert int((side.astype(np.int64) ** 2).sum()) == (
        metadata.padded_width * metadata.padded_height
    )


def leaf_index_map(leaves, metadata):
    index = torch.full((metadata.padded_height, metadata.padded_width), -1)
    for i, (x, y, side) in enumerate(leaves.tolist()):
        index[y : y + side, x : x + side] = i
    return index


def random_image(width, height, seed=0, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (3, height, width), dtype=torch.uint8, generator=generator
    ).to(device)


# ----------------------------------------------------------------- preprocessing


@pytest.mark.parametrize(
    "size, expected",
    [
        # (W, H) -> (k, S_global, Wp, Hp, Pleft, Pright, Ptop, Pbottom)
        ((1254, 1254), (3, 128, 1280, 1280, 13, 13, 13, 13)),
        ((4000, 6000), (6, 1024, 4096, 6144, 48, 48, 72, 72)),
        ((301, 200), (3, 128, 384, 256, 41, 42, 28, 28)),  # odd padding -> right
        ((200, 301), (3, 128, 256, 384, 28, 28, 41, 42)),  # odd padding -> bottom
        ((128, 256), (3, 128, 128, 256, 0, 0, 0, 0)),  # no padding needed
        ((1, 1), (3, 128, 128, 128, 63, 64, 63, 64)),
    ],
)
def test_metadata_formulas(size, expected):
    m = Foveator(rho=0.1).get_metadata(size)
    assert (m.width, m.height) == size
    assert (
        m.k,
        m.s_global,
        m.padded_width,
        m.padded_height,
        m.pad_left,
        m.pad_right,
        m.pad_top,
        m.pad_bottom,
    ) == expected
    assert m.pad_left + m.width + m.pad_right == m.padded_width
    assert m.pad_top + m.height + m.pad_bottom == m.padded_height


def test_k_matches_the_formula():
    foveator = Foveator(rho=0.1)
    for longest_side in range(1, 12001):
        k = foveator.get_metadata((longest_side, 1)).k
        assert k == max(3, math.ceil(math.log2(0.1 * longest_side / 16))), longest_side
    # Exact powers of two of 0.1 * L / 16: the smaller k is enough, one more pixel is not.
    for longest_side, k in [(1280, 3), (1281, 4), (2560, 4), (2561, 5), (5121, 6)]:
        assert foveator.get_metadata((1, longest_side)).k == k


def test_radius_uses_original_size_not_padded():
    m = Foveator(rho=0.2).get_metadata((1254, 700))
    assert m.foveal_radius == 0.2 * 1254
    assert m.foveal_scale == 128.0
    m = Foveator(rho=0.05).get_metadata((1254, 700))
    assert m.foveal_scale == m.foveal_radius == 0.05 * 1254


def test_prompts_are_translated_not_rescaled():
    foveator = Foveator(rho=0.05)
    prompt = (250, 7)
    leaves, m = foveator.build_leaves((301, 200), [prompt])
    px, py = prompt[0] + m.pad_left, prompt[1] + m.pad_top
    x, y, side = leaves.unbind(-1)
    containing = (x <= px) & (px < x + side) & (y <= py) & (py < y + side)
    assert containing.sum() == 1
    assert side[containing].item() == 16


def test_preprocess_uint8():
    foveator = Foveator(rho=0.1)
    image = random_image(301, 200)
    m = foveator.get_metadata((301, 200))
    out = foveator.preprocess_image(image)
    assert out.dtype == torch.float32
    assert out.shape == (3, m.padded_height, m.padded_width)
    real = out[:, m.pad_top : m.pad_top + 200, m.pad_left : m.pad_left + 301]
    assert torch.equal(real, image.to(torch.float32) / 255.0)

    # Everything outside the real rectangle is the (unquantized) ImageNet mean.
    mean = torch.tensor(IMAGENET_MEAN)
    is_padding = torch.ones(m.padded_height, m.padded_width, dtype=torch.bool)
    is_padding[m.pad_top : m.pad_top + 200, m.pad_left : m.pad_left + 301] = False
    assert is_padding.any()
    assert torch.equal(out[:, is_padding], mean.view(3, 1).expand(-1, int(is_padding.sum())))
    assert not torch.equal(mean, (mean * 255).round() / 255)


def test_preprocess_float_is_not_rescaled():
    foveator = Foveator(rho=0.1)
    image = torch.rand(3, 40, 130, dtype=torch.float64) * 0.5  # max well below 1
    m = foveator.get_metadata((130, 40))
    out = foveator.preprocess_image(image)
    assert out.dtype == torch.float32
    real = out[:, m.pad_top : m.pad_top + 40, m.pad_left : m.pad_left + 130]
    assert torch.equal(real, image.to(torch.float32))


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(40, 130, 3, dtype=torch.uint8),  # (H, W, C) layout
        torch.zeros(3, 40, dtype=torch.uint8),
        torch.zeros(1, 40, 130, dtype=torch.uint8),
        torch.zeros(3, 40, 130, dtype=torch.int32),
        torch.zeros(3, 40, 130, dtype=torch.bool),
        torch.full((3, 40, 130), 255.0),  # float image in [0, 255]
        torch.full((3, 40, 130), -0.1),
        torch.full((3, 40, 130), float("nan")),
        torch.full((3, 40, 130), float("inf")),
        torch.zeros(3, 0, 10),  # empty images
        torch.zeros(3, 10, 0),
    ],
)
def test_preprocess_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        Foveator(rho=0.1).preprocess_image(image)


# ------------------------------------------------------------------------- field


def test_round_half_down():
    values = [0.49, 0.5, 0.51, 1.5, 2.5, 2.51, -0.5, 0.0]
    assert [round_half_down(t) for t in values] == [0, 0, 1, 1, 2, 3, -1, 0]


def test_field_at_native_and_foveal_radius():
    foveator = Foveator(rho=0.2)
    m = foveator.get_metadata((1000, 600))  # Rf = 200, Sf = S_global = 128
    assert (m.foveal_radius, m.foveal_scale, m.s_global) == (200.0, 128.0, 128)

    # d = Rn belongs to the native disc; just outside the field jumps to 32.
    assert foveator.continuous_scale(0.0, m) == 16.0
    assert foveator.continuous_scale(32.0, m) == 16.0
    just_outside = foveator.continuous_scale(math.nextafter(32.0, math.inf), m)
    assert 32.0 <= just_outside < 32.0 + 1e-9
    assert foveator.discrete_scale(32.0, m) == 16
    assert foveator.discrete_scale(math.nextafter(32.0, math.inf), m) == 32

    # Interpolation, then S_global from d = Rf (included) onwards.
    assert foveator.continuous_scale(100.0, m) == 32.0 + 96.0 * 68.0 / 168.0
    assert foveator.continuous_scale(math.nextafter(200.0, 0.0), m) <= 128.0
    assert foveator.continuous_scale(200.0, m) == 128.0
    assert foveator.continuous_scale(1e6, m) == 128.0

    # With Sf < S_global there is a second jump at d = Rf.
    foveator = Foveator(rho=0.05)
    m = foveator.get_metadata((1000, 600))  # Rf = Sf = 50
    assert foveator.continuous_scale(math.nextafter(50.0, 0.0), m) == pytest.approx(50.0)
    assert foveator.discrete_scale(math.nextafter(50.0, 0.0), m) == 64
    assert foveator.continuous_scale(50.0, m) == 128.0
    assert foveator.discrete_scale(50.0, m) == 128


@pytest.mark.parametrize("longest_side, rf", [(200, 20.0), (320, 32.0)])
def test_field_without_interpolation_region(longest_side, rf):
    # Rf < Rn and Rf == Rn: 16 inside the native disc, S_global outside, and the division
    # by (Rf - Rn) is never evaluated (for Rf == Rn it would raise ZeroDivisionError).
    foveator = Foveator(rho=0.1)
    m = foveator.get_metadata((longest_side, 100))
    assert m.foveal_radius == rf
    for d in [0.0, 10.0, rf, 31.999, 32.0]:
        assert foveator.continuous_scale(d, m) == 16.0
        assert foveator.discrete_scale(d, m) == 16
    for d in [math.nextafter(32.0, math.inf), 32.5, 40.0, 1000.0]:
        assert foveator.continuous_scale(d, m) == 128.0
        assert foveator.discrete_scale(d, m) == 128


def test_quantization_thresholds():
    foveator = Foveator(rho=0.1)
    m = foveator.get_metadata((6000, 4000))  # S_global = 1024, Rf = Sf = 600
    # With Sf == Rf the interpolation is s_cont(d) = d (up to rounding).
    for d in [40.0, 90.0, 300.0, 599.0]:
        assert foveator.continuous_scale(d, m) == pytest.approx(d, rel=1e-12)

    # Exact scales stay where they are.
    for scale in [64, 128, 256, 512]:
        assert foveator.discrete_scale(float(scale), m) == scale

    # The threshold between a and 2a is a * sqrt(2): a just below it, 2a just above.
    for a in [32, 64, 128, 256]:
        threshold = a * math.sqrt(2)
        assert foveator.discrete_scale(threshold * (1 - 1e-9), m) == a
        assert foveator.discrete_scale(threshold * (1 + 1e-9), m) == 2 * a

    # Admissible values only, non-decreasing in the distance.
    values = [foveator.discrete_scale(d / 4, m) for d in range(0, 4000)]
    assert set(values) == {16, 32, 64, 128, 256, 512, 1024}
    assert values == sorted(values)


# ---------------------------------------------------------------------- quadtree


def test_handcrafted_tree_and_order():
    # One 128 root, prompt on pixel (0, 0), Rf = 12.8 < Rn: only the native disc refines.
    # The 32-cells at (32, 0) and (0, 32) contain a pixel at distance EXACTLY 32 and are
    # split; the one at (32, 32) starts at distance 32 * sqrt(2) and is not.
    leaves, m = Foveator(rho=0.1).build_leaves((128, 128), [(0, 0)])
    assert leaves.dtype == torch.int64
    assert leaves.tolist() == [
        [0, 0, 16], [16, 0, 16], [0, 16, 16], [16, 16, 16],
        [32, 0, 16], [48, 0, 16], [32, 16, 16], [48, 16, 16],
        [0, 32, 16], [16, 32, 16], [0, 48, 16], [16, 48, 16],
        [32, 32, 32],
        [64, 0, 64], [0, 64, 64], [64, 64, 64],
    ]  # fmt: skip
    assert len(leaves) == 1 + 3 * 5


def test_cell_minimum_is_over_pixels_not_over_a_continuous_domain():
    # Rf = 12.8 < Rn, so a cell is refined only if one of its PIXELS is within 32 px.
    # Cell [32, 64) x [32, 64): with the prompt at (40, 0) the pixel (40, 32) is at distance
    # exactly 32 -> refined. With the prompt at (40.5, 0) the nearest pixels, (40, 32) and
    # (41, 32), are at sqrt(32**2 + 0.5**2) > 32 -> not refined, although the continuous
    # square would touch the disc at (40.5, 32).
    foveator = Foveator(rho=0.1)
    on_pixel, _ = foveator.build_leaves((128, 128), [(40, 0)])
    between_pixels, _ = foveator.build_leaves((128, 128), [(40.5, 0)])
    assert [32, 32, 32] not in on_pixel.tolist()
    assert [32, 32, 16] in on_pixel.tolist()
    assert [32, 32, 32] in between_pixels.tolist()


def random_cases():
    rng = np.random.default_rng(0)
    cases = []
    for index in range(48):
        width, height = (int(v) for v in rng.integers(1, 700, size=2))
        if index % 6 == 0:
            width = int(rng.integers(1300, 2000))  # S_global = 256
        num_prompts = int(rng.integers(1, 5))
        xs = rng.uniform(0, width - 1, size=num_prompts)
        ys = rng.uniform(0, height - 1, size=num_prompts)
        if index % 2 == 0:  # integer prompts in half of the cases
            xs, ys = np.round(xs), np.round(ys)
        prompts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        rho = [0.02, 0.05, 0.1, 0.2, 0.5, 3.0][index % 6]
        cases.append((width, height, prompts, rho))
    # Corners, cell borders, half-pixel prompts, Rf == Rn, coincident and adjacent prompts.
    cases += [
        (640, 384, [(0, 0), (639, 383)], 0.1),
        (640, 384, [(127, 127), (128, 128), (255.5, 191.5)], 0.2),
        (320, 200, [(160, 100)], 0.1),
        (320, 200, [(31.5, 31.5), (32, 64)], 0.1),
        (500, 500, [(250, 250), (250, 250), (251, 250)], 0.05),
        (97, 97, [(96, 0)], 0.3),
    ]
    return cases


@pytest.mark.parametrize("width, height, prompts, rho", random_cases())
def test_leaves_match_dense_reference(width, height, prompts, rho):
    foveator = Foveator(rho=rho)
    leaves, m = foveator.build_leaves((width, height), prompts)
    field = reference_field(m, padded(prompts, m))
    expected, num_splits = reference_leaves(field, m.s_global)

    # Same leaves in the same order, not only the same count.
    assert leaves.tolist() == [list(leaf) for leaf in expected]

    check_partition(leaves, m)
    num_roots = (m.padded_width // m.s_global) * (m.padded_height // m.s_global)
    assert len(leaves) == num_roots + 3 * num_splits
    assert num_roots <= len(leaves) <= m.padded_width * m.padded_height // 256

    # Stopping criterion: no leaf could still be split.
    for x, y, side in expected:
        assert side == 16 or side <= field[y : y + side, x : x + side].min()


@pytest.mark.parametrize("rho", [0.02, 0.1, 0.4])
def test_many_prompts_match_dense_reference(rho):
    # The per-subtree pruning of far prompts must not change the partition.
    rng = np.random.default_rng(5)
    width, height = 900, 700
    prompts = [(float(x), float(y)) for x, y in rng.uniform(0, [width - 1, height - 1], size=(150, 2))]
    leaves, m = Foveator(rho=rho).build_leaves((width, height), prompts)
    field = reference_field(m, padded(prompts, m))
    expected, _ = reference_leaves(field, m.s_global)
    assert leaves.tolist() == [list(leaf) for leaf in expected]
    check_partition(leaves, m)


def test_roots_without_prompt_are_refined_too():
    leaves, m = Foveator(rho=0.2).build_leaves((1000, 128), [(118, 64)])
    assert m.padded_width // m.s_global == 8
    prompt_root = (118 + m.pad_left) // m.s_global
    x, _, side = leaves.unbind(-1)
    other_roots = x // m.s_global != prompt_root
    assert (side[other_roots] < m.s_global).any()


def test_deterministic_and_stateless_across_geometries():
    foveator = Foveator(rho=0.1)
    state = dict(vars(foveator))
    first, m_first = foveator.build_leaves((640, 384), [(100, 50), (600, 300)])
    other, m_other = foveator.build_leaves((301, 900), [(5.25, 880)])
    again, m_again = foveator.build_leaves((640, 384), [(100, 50), (600, 300)])
    assert torch.equal(first, again) and m_first == m_again
    assert m_other != m_first and len(other) != len(first)
    check_partition(other, m_other)
    assert vars(foveator) == state  # nothing about the last image is stored
    assert len(list(foveator.buffers())) == 0 and len(list(foveator.parameters())) == 0


def test_adding_prompts_never_removes_tokens():
    foveator = Foveator(rho=0.1)
    prompts = [(100, 100), (700, 400), (400, 50), (101, 100)]
    counts = [
        len(foveator.build_leaves((800, 500), prompts[:n])[0])
        for n in range(1, len(prompts) + 1)
    ]
    assert counts == sorted(counts) and counts[0] < counts[1]


def test_build_leaves_accepts_tensors_and_keeps_device(device):
    foveator = Foveator(rho=0.1)
    from_list, _ = foveator.build_leaves((640, 384), [(100, 50), (600, 300)])
    for dtype in [torch.int64, torch.float32, torch.float64]:
        prompts = torch.tensor([[100, 50], [600, 300]], dtype=dtype, device=device)
        leaves, _ = foveator.build_leaves((640, 384), prompts)
        assert leaves.device.type == device.type
        assert torch.equal(leaves.cpu(), from_list)


def test_python_prompts_keep_float64_precision():
    # 31.9999999 is not representable in float32 (it would become 32.0): the cell at
    # (64, 0) is at distance 32.0000001, i.e. outside the native disc, and must not be
    # refined; with the prompt rounded to 32.0 the distance would be exactly 32.
    foveator = Foveator(rho=0.1)
    prompt = (31.9999999, 0)
    assert torch.tensor([prompt], dtype=torch.float32).tolist() == [[32.0, 0.0]]
    from_list, _ = foveator.build_leaves((128, 128), [prompt])
    from_tuple, _ = foveator.build_leaves((128, 128), [list(prompt)])
    from_float64, _ = foveator.build_leaves((128, 128), torch.tensor([prompt], dtype=torch.float64))
    assert torch.equal(from_list, from_float64) and torch.equal(from_tuple, from_float64)
    assert [64, 0, 64] in from_list.tolist()
    rounded, _ = foveator.build_leaves((128, 128), torch.tensor([prompt], dtype=torch.float32))
    assert [64, 0, 64] not in rounded.tolist()  # tensors keep the precision they come with


def test_default_dtype_does_not_change_the_float32_contract():
    foveator = Foveator(rho=0.1)
    image = random_image(130, 40)
    expected = foveator(image, [(0.5, 0)])
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        out = foveator(image, [(0.5, 0)])
        assert foveator.preprocess_image(image).dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)
    assert out.tokens.dtype == torch.float32
    assert torch.equal(out.tokens, expected.tokens) and torch.equal(out.leaves, expected.leaves)


@pytest.mark.parametrize(
    "prompts",
    [
        [],
        [[True, False]],
        torch.zeros(0, 2),
        [10, 20],  # a single point must still be (1, 2)
        [[10, 20, 30]],
        [[float("nan"), 20]],
        [[float("inf"), 20]],
        [[-1, 20]],
        [[640, 20]],  # x == W is outside
        [[639.5, 20]],
        [[10, 384]],
        torch.tensor([[True, False]]),
        "ab",
        [[1, 2], [3]],  # ragged
    ],
)
def test_build_leaves_rejects_invalid_prompts(prompts):
    with pytest.raises(ValueError):
        Foveator(rho=0.1).build_leaves((640, 384), prompts)


@pytest.mark.parametrize(
    "image_size",
    [(0, 10), (10, -1), (10,), (10, 10, 3), (10.5, 10), (float("inf"), 10), (float("nan"), 10), ("a", "b")],
)
def test_build_leaves_rejects_invalid_sizes(image_size):
    with pytest.raises(ValueError):
        Foveator(rho=0.1).build_leaves(image_size, [(0, 0)])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(rho=0),
        dict(rho=-0.1),
        dict(rho=float("nan")),
        dict(rho=float("inf")),
        dict(rho="0.1"),
        dict(rho=0.1, token_size=0),
        dict(rho=0.1, token_size=16.0),
        dict(rho=0.1, min_k=0),
        dict(rho=0.1, native_radius=16),  # the field would not be monotonic
    ],
)
def test_constructor_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        Foveator(**kwargs)


# --------------------------------------------------------- notebook regression

# experiments/experiments_en.ipynb: image sizes (cell 2), prompts in original coordinates
# (cells 6 and 22) and the output of cell 134 (section 23, global quadtree).
NOTEBOOK_IMAGES = {
    "Scrivania": ((1254, 1254), [(583, 930), (195, 733)]),
    "Solidi": ((4000, 6000), [(1280, 2822), (2860, 4464)]),
}
NOTEBOOK_COUNTS = {
    ("Scrivania", 1, 0.2): {16: 36, 32: 23, 64: 28, 128: 91},
    ("Scrivania", 1, 0.1): {16: 36, 32: 11, 64: 19, 128: 94},
    ("Scrivania", 1, 0.05): {16: 36, 32: 11, 64: 7, 128: 97},
    ("Scrivania", 2, 0.2): {16: 72, 32: 46, 64: 64, 128: 80},
    ("Scrivania", 2, 0.1): {16: 72, 32: 22, 64: 38, 128: 88},
    ("Scrivania", 2, 0.05): {16: 72, 32: 22, 64: 18, 128: 93},
    ("Solidi", 1, 0.2): {16: 36, 32: 7, 64: 28, 128: 16, 256: 26, 512: 16, 1024: 18},
    ("Solidi", 1, 0.1): {16: 36, 32: 7, 64: 20, 128: 14, 256: 23, 512: 9, 1024: 20},
    ("Solidi", 1, 0.05): {16: 36, 32: 7, 64: 20, 128: 14, 256: 11, 512: 4, 1024: 22},
    ("Solidi", 2, 0.2): {16: 68, 32: 23, 64: 50, 128: 41, 256: 42, 512: 30, 1024: 13},
    ("Solidi", 2, 0.1): {16: 68, 32: 23, 64: 38, 128: 32, 256: 41, 512: 23, 1024: 15},
    ("Solidi", 2, 0.05): {16: 68, 32: 23, 64: 38, 128: 32, 256: 21, 512: 8, 1024: 20},
}
NOTEBOOK_TOTALS = [178, 160, 151, 262, 220, 205, 147, 129, 114, 267, 240, 210]


def test_notebook_table_is_transcribed_consistently():
    assert [sum(c.values()) for c in NOTEBOOK_COUNTS.values()] == NOTEBOOK_TOTALS


@pytest.mark.parametrize("name, num_prompts, rho", list(NOTEBOOK_COUNTS))
def test_notebook_regression(name, num_prompts, rho):
    size, prompts = NOTEBOOK_IMAGES[name]
    prompts = prompts[:num_prompts]
    leaves, m = Foveator(rho=rho).build_leaves(size, prompts)

    sides, counts = torch.unique(leaves[:, 2], return_counts=True)
    assert dict(zip(sides.tolist(), counts.tolist())) == NOTEBOOK_COUNTS[(name, num_prompts, rho)]

    # Leaves (and order) of the notebook pipeline, which measures distances in float32.
    field = reference_field(m, padded(prompts, m), float32_distance=True)
    expected, _ = reference_leaves(field, m.s_global)
    assert leaves.tolist() == [list(leaf) for leaf in expected]


# -------------------------------------------------------------------- extraction


def corner_case(device="cpu"):
    """130 x 40 image, prompt on its top-left pixel: native leaves of pure padding exist."""
    foveator = Foveator(rho=0.3)
    image = random_image(130, 40, device=device)
    return foveator, image, foveator(image, [(0, 0)])


def test_forward_output_contract(device):
    foveator, image, out = corner_case(device)
    assert isinstance(out, FoveationOutput)
    tokens, leaves, valid_mask, m = out
    n = len(leaves)
    assert tokens.shape == (n, 3, 16, 16) and tokens.dtype == torch.float32
    assert leaves.shape == (n, 3) and leaves.dtype == torch.int64
    assert valid_mask.shape == (n,) and valid_mask.dtype == torch.bool
    for tensor in (tokens, leaves, valid_mask):
        assert tensor.device.type == device.type
    assert tokens.min() >= 0 and tokens.max() <= 1

    # forward is exactly the composition of the public steps.
    expected_leaves, expected_m = foveator.build_leaves((130, 40), [(0, 0)])
    assert m == expected_m and torch.equal(leaves.cpu(), expected_leaves)
    padded_image = foveator.preprocess_image(image)
    assert torch.equal(tokens, foveator.extract_foveated_image(padded_image, leaves))
    assert torch.equal(valid_mask, foveator.get_in_bounds_tokens(leaves, m))

    # Geometry needed by the future positional encoder is available and well defined.
    x, y, side = leaves.unbind(-1)
    cx = (x + side / 2) / m.padded_width
    cy = (y + side / 2) / m.padded_height
    level = torch.log2(side / 16)
    assert ((cx > 0) & (cx < 1) & (cy > 0) & (cy < 1)).all()
    assert torch.equal(level, level.round()) and level.min() == 0 and level.max() <= m.k


def test_native_tokens_are_source_pixels(device):
    foveator, image, (tokens, leaves, _, m) = corner_case(device)
    padded_image = foveator.preprocess_image(image)
    native = (leaves[:, 2] == 16).nonzero().flatten().tolist()
    assert len(native) > 0
    for i in native:
        x, y, _ = leaves[i].tolist()
        assert torch.equal(tokens[i], padded_image[:, y : y + 16, x : x + 16])
    # ... which, inside the image, are the uint8 pixels divided by 255 and nothing else.
    i = next(
        i for i in native
        if leaves[i, 0] >= m.pad_left and leaves[i, 1] >= m.pad_top
    )  # fmt: skip
    x, y = leaves[i, 0] - m.pad_left, leaves[i, 1] - m.pad_top
    assert torch.equal(tokens[i], image[:, y : y + 16, x : x + 16].float() / 255.0)


def test_pyramid_matches_direct_area_average(device):
    foveator = Foveator(rho=0.1)
    image = random_image(1500, 700, device=device)  # S_global = 256: levels 0..4
    tokens, leaves, _, m = foveator(image, [(300, 300), (1400.5, 20.25)])
    assert set(leaves[:, 2].tolist()) == {16, 32, 64, 128, 256}
    padded_image = foveator.preprocess_image(image).double()

    max_error = 0.0
    truncated = 0
    for token, (x, y, side) in zip(tokens, leaves.tolist()):
        scale = side // 16
        direct = (
            padded_image[:, y : y + side, x : x + side]
            .reshape(3, 16, scale, 16, scale)
            .mean(dim=(2, 4))
        )
        max_error = max(max_error, (token.double() - direct).abs().max().item())
        if scale > 1:
            # The STT integer pipeline would have given floor(mean of the bytes).
            as_bytes = token.double() * 255
            truncated += ((as_bytes - as_bytes.floor()).abs() > 1e-3).sum().item()
    # Values are in [0, 1] and each level adds a few float32 rounding errors (eps = 6e-8):
    # 1e-6 separates rounding noise from any real difference (1 / 255 = 4e-3).
    assert max_error < 1e-6
    assert truncated > 0  # fractional parts are kept, not floored
    assert tokens.dtype == torch.float32


def test_extraction_follows_leaf_order():
    foveator, image, (tokens, leaves, _, _) = corner_case()
    padded_image = foveator.preprocess_image(image)
    permutation = torch.randperm(len(leaves), generator=torch.Generator().manual_seed(0))
    shuffled = foveator.extract_foveated_image(padded_image, leaves[permutation])
    assert torch.equal(shuffled, tokens[permutation])
    assert foveator.extract_foveated_image(padded_image, leaves[:0]).shape == (0, 3, 16, 16)


def test_padding_is_zero_after_normalization(device):
    foveator = Foveator(rho=0.3)
    image = random_image(130, 800, device=device)  # S_global = 128, wide lateral padding
    tokens, leaves, valid_mask, m = foveator(image, [(0, 0), (129, 799)])
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    normalized = (tokens - mean) / std

    outside = ~valid_mask
    sides_outside = set(leaves[outside, 2].tolist())
    assert 16 in sides_outside and max(sides_outside) > 16
    # Native padding is the mean itself: exactly zero.
    assert (normalized[outside & (leaves[:, 2] == 16)] == 0).all()
    # Pooled padding is an average of equal float32 values: it can differ from the mean by a
    # few units in the last place (eps = 6e-8) per level, i.e. below 1e-5 after dividing by std.
    assert normalized[outside].abs().max() < 1e-5
    # Mixed leaves are not zero: the mask, not the color, tells padding from image.
    assert normalized[valid_mask].abs().max() > 0.1


@pytest.mark.parametrize(
    "leaves",
    [
        torch.tensor([[0, 0, 48]]),  # not 16 * 2**j
        torch.tensor([[0, 0, 8]]),
        torch.tensor([[0, 0, 0]]),
        torch.tensor([[16, 0, 32]]),  # not aligned
        torch.tensor([[0, 128, 16]]),  # outside (Hp = 128)
        torch.tensor([[-16, 0, 16]]),
        torch.tensor([[0, 0, 16]], dtype=torch.int32),
        torch.tensor([0, 0, 16]),
        torch.tensor([[0.0, 0.0, 16.0]]),
    ],
)
def test_extraction_rejects_invalid_leaves(leaves):
    foveator = Foveator(rho=0.1)
    padded_image = torch.zeros(3, 128, 256)
    with pytest.raises(ValueError):
        foveator.extract_foveated_image(padded_image, leaves)


@pytest.mark.parametrize(
    "padded_image",
    [
        torch.zeros(3, 128, 256, dtype=torch.uint8),
        torch.zeros(3, 128, 256, dtype=torch.float64),
        torch.zeros(1, 128, 256),
        torch.zeros(128, 256),
    ],
)
def test_extraction_rejects_invalid_images(padded_image):
    with pytest.raises(ValueError):
        Foveator(rho=0.1).extract_foveated_image(padded_image, torch.tensor([[0, 0, 16]]))


# ---------------------------------------------------------------------- validity


def test_validity_of_inner_mixed_outer_and_border_leaves():
    foveator = Foveator(rho=0.1)
    m = foveator.get_metadata((97, 97))
    # Real image: [15, 112) x [15, 112) inside 128 x 128.
    assert (m.pad_left, m.pad_top, m.padded_width, m.padded_height) == (15, 15, 128, 128)
    leaves = torch.tensor(
        [
            [16, 16, 16],  # fully inside
            [96, 96, 16],  # fully inside, touching the real border at 112
            [0, 0, 16],  # mixed: exactly ONE real pixel, (15, 15)
            [0, 0, 128],  # mixed: the whole root
            [0, 32, 16],  # mixed: one real column
            [112, 0, 16],  # starts exactly at the right border: half-open -> outside
            [0, 112, 16],  # starts exactly at the bottom border -> outside
            [112, 112, 16],  # corner, outside
        ]
    )
    valid = foveator.get_in_bounds_tokens(leaves, m)
    assert valid.dtype == torch.bool
    assert valid.tolist() == [True, True, True, True, True, False, False, False]


@pytest.mark.parametrize("width, height, prompts, rho", random_cases()[:12])
def test_validity_matches_pixel_count(width, height, prompts, rho):
    foveator = Foveator(rho=rho)
    leaves, m = foveator.build_leaves((width, height), prompts)
    is_real = torch.zeros(m.padded_height, m.padded_width, dtype=torch.bool)
    is_real[m.pad_top : m.pad_top + height, m.pad_left : m.pad_left + width] = True
    expected = [
        bool(is_real[y : y + side, x : x + side].any()) for x, y, side in leaves.tolist()
    ]
    valid = foveator.get_in_bounds_tokens(leaves, m)
    assert valid.tolist() == expected
    assert len(valid) == len(leaves)  # invalid leaves are flagged, never dropped


def test_padding_only_leaves_are_kept_in_the_sequence():
    _, _, (tokens, leaves, valid_mask, m) = corner_case()
    assert (~valid_mask).any() and valid_mask.any()
    assert len(tokens) == len(leaves) == len(valid_mask)
    check_partition(leaves, m)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    assert torch.allclose(tokens[~valid_mask], mean.expand(-1, -1, 16, 16), atol=1e-6)


# ---------------------------------------------------------------- reconstruction


def expected_reconstruction(tokens, leaves, m):
    """Per-pixel lookup, independent from the per-leaf upsampling of the implementation."""
    index = leaf_index_map(leaves, m)
    assert (index >= 0).all()
    x, y, side = (leaves[index][..., i] for i in range(3))
    rows = torch.arange(m.padded_height).view(-1, 1).expand_as(index)
    cols = torch.arange(m.padded_width).view(1, -1).expand_as(index)
    scale = side // 16
    full = tokens[index, :, (rows - y) // scale, (cols - x) // scale].permute(2, 0, 1)
    return full[:, m.pad_top : m.pad_top + m.height, m.pad_left : m.pad_left + m.width]


@pytest.mark.parametrize("channels", [1, 3, 5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int64])
def test_reconstruction_of_synthetic_tokens(channels, dtype, device):
    foveator = Foveator(rho=0.1)
    leaves, m = foveator.build_leaves((301, 200), [(20, 180), (290.5, 3)])
    n = len(leaves)
    generator = torch.Generator().manual_seed(1)
    # Every token is distinguishable (offset 1000 * i) and has negative, non-constant values.
    tokens = torch.randint(-400, 400, (n, channels, 16, 16), generator=generator)
    tokens = (tokens + 1000 * torch.arange(n).view(-1, 1, 1, 1)).to(dtype)
    if dtype.is_floating_point:
        tokens = tokens / 7  # continuous values, like logits

    out = foveator.reconstruct(tokens.to(device), leaves.to(device), m)
    assert out.shape == (channels, 200, 301)
    assert out.dtype == dtype and out.device.type == device.type
    assert torch.equal(out.cpu(), expected_reconstruction(tokens, leaves, m))
    if dtype.is_floating_point:
        assert out.min() < 0 and out.max() > 1  # no sigmoid, threshold or clamp

    # The original STT name is an alias of the same algorithm.
    alias = foveator.generate_foveated_visualization(tokens.to(device), leaves.to(device), m)
    assert torch.equal(alias, out)

    # Positions come from leaves[i] only: a joint permutation changes nothing.
    permutation = torch.randperm(n, generator=generator)
    shuffled = foveator.reconstruct(tokens[permutation].to(device), leaves[permutation].to(device), m)
    assert torch.equal(shuffled, out)


def test_reconstruction_round_trip(device):
    foveator = Foveator(rho=0.2)
    image = random_image(301, 200, device=device)
    tokens, leaves, valid_mask, m = foveator(image, [(150, 100)])
    out = foveator.reconstruct(tokens, leaves, m)
    assert out.shape == image.shape and out.dtype == torch.float32

    # Pixels covered by native leaves are reproduced exactly; the others are block averages.
    index = leaf_index_map(leaves.cpu(), m)
    native = (leaves.cpu()[:, 2] == 16)[index]
    native = native[m.pad_top : m.pad_top + 200, m.pad_left : m.pad_left + 301].to(device)
    assert native.any() and not native.all()
    reference = image.float() / 255.0
    assert torch.equal(out[:, native], reference[:, native])
    assert not torch.equal(out, reference)


def test_reconstruction_rejects_misaligned_inputs():
    foveator = Foveator(rho=0.1)
    leaves, m = foveator.build_leaves((301, 200), [(20, 180)])
    tokens = torch.zeros(len(leaves), 1, 16, 16)
    with pytest.raises(ValueError):
        foveator.reconstruct(tokens[:-1], leaves, m)
    with pytest.raises(ValueError):
        foveator.reconstruct(tokens[0], leaves, m)
    with pytest.raises(ValueError):
        foveator.reconstruct(torch.zeros(len(leaves), 1, 8, 8), leaves, m)
    with pytest.raises(ValueError):
        # Leaves of a larger padded domain than the one described by the metadata.
        foveator.reconstruct(tokens, leaves + torch.tensor([m.padded_width, 0, 0]), m)
