# Adapted from `segment_this_thing/foveation.py` of Segment This Thing (STT),
# Copyright (c) Meta Platforms, Inc. and affiliates.
# https://github.com/facebookresearch/segment_this_thing
#
# STT is licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# license (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/). This file is an
# adaptation of the original `Foveator` and is therefore shared under the same license:
# non-commercial use only, with attribution to Meta. Meta does not endorse this adaptation.
#
# Changes with respect to the original: the fixed
# single-prompt ring pattern and the 1280 x 1280 crop were replaced by a dynamic multi-foveal
# tokenization of the whole image, built as a forest of quadtrees conditioned on K >= 1 point
# prompts; the integral image was replaced by a float32 average-pooling pyramid; the validity
# mask, the reconstruction and the interface were rewritten accordingly. The interface style
# of the original (method names, docstring layout) is kept where it still makes sense.

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence, Tuple, Union

import torch

# Same values as segment_this_thing.utils.get_imagenet_mean / get_imagenet_std, for
# float RGB in [0, 1]. The mean is the padding color; the std is only needed by the
# normalization, which is external to the Foveator.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Coefficient of the k(L) formula, S_global >= L / 10. It is a fixed design constant
# (the largest STT patch, 128 px, is 10% of the 1280 px STT crop), not a hyperparameter.
_GLOBAL_SCALE_DIVISOR = 10


def round_half_down(t: float) -> int:
    """
    Rounds to the nearest integer; exact ties (x.5) are resolved towards the lower integer.
    """
    return math.ceil(t - 0.5)


@dataclass(frozen=True)
class FoveationMetadata:
    """
    Geometry of the padded domain of one image. All values are in pixels, sizes follow
    the (width, height) convention and the padded domain has its origin in the top-left
    corner. In the notation of the specification:

    - width, height: W, H (original image)
    - padded_width, padded_height: Wp, Hp (multiples of s_global)
    - pad_left, pad_top, pad_right, pad_bottom: Pleft, Ptop, Pright, Pbottom
    - s_global: S_global = token_size * 2**k, the side of the quadtree root cells
    - k: k(L), the number of quadtree levels above the native one
    - foveal_radius: Rf = rho * max(W, H), computed from the ORIGINAL size
    - foveal_scale: Sf = max(token_size, min(S_global, Rf))

    The real image occupies [pad_left, pad_left + width) x [pad_top, pad_top + height).
    """

    width: int
    height: int
    padded_width: int
    padded_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    s_global: int
    k: int
    foveal_radius: float
    foveal_scale: float


class FoveationOutput(NamedTuple):
    """
    Result of `Foveator.forward`. The three tensors are aligned index by index:
    tokens[i] <-> leaves[i] <-> valid_mask[i].

    - tokens (N, 3, token_size, token_size): float32 RGB in [0, 1], NOT normalized.
    - leaves (N, 3): int64 rows (x, y, side) in pixels of the padded image.
    - valid_mask (N): bool, True = the leaf contains at least one real pixel.
    - metadata: the FoveationMetadata of the image.
    """

    tokens: torch.Tensor
    leaves: torch.Tensor
    valid_mask: torch.Tensor
    metadata: FoveationMetadata


class Pyramid:
    """
    The pyramid of 2 x 2 average poolings of planes in the padded domain: level j is level j - 1
    pooled once, so a leaf of side token_size * 2**j reads its token_size x token_size window in
    level j. A level is computed the first time it is asked for and then kept; it is only read.
    """

    def __init__(self, base: torch.Tensor) -> None:
        self.levels = [base]

    def __getitem__(self, level: int) -> torch.Tensor:
        while len(self.levels) <= level:
            self.levels.append(
                torch.nn.functional.avg_pool2d(self.levels[-1], kernel_size=2, stride=2)
            )
        return self.levels[level]


class PreparedImage(NamedTuple):
    """
    Result of `Foveator.prepare_image`: the work on one image that does not depend on the prompts
    (float32 conversion, padding, pooling pyramid), done once for every tokenization of that image.
    `Foveator.forward` takes it in place of the image and gives the same output. It belongs to
    the caller: the Foveator keeps nothing.

    - pyramid: the Pyramid of the padded image (pyramid[0] is the output of preprocess_image).
    - width, height: the size of the ORIGINAL image.
    """

    pyramid: Pyramid
    width: int
    height: int


def _min_axis_distance(p: float, lower: int, upper: int) -> float:
    """
    Minimum of |n - p| over the INTEGER pixel coordinates n in [lower, upper].

    For an integer p this is max(lower - p, 0, p - upper), i.e. the formula of the
    specification with upper = lower + side - 1. For a non-integer p inside the range
    the nearest pixel is not at distance zero, so the two neighbouring integers are
    compared: the minimum stays a minimum over pixels, not over a continuous domain.
    """
    if p <= lower:
        return lower - p
    if p >= upper:
        return p - upper
    below = math.floor(p)
    return min(p - below, (below + 1) - p)


def _to_prompt_tensor(prompts) -> torch.Tensor:
    """
    Converts the prompts to a tensor without losing precision: tensors are used as they are,
    while Python numbers go straight to float64 (through the default dtype, float32, a prompt
    such as 31.9999999 would become 32.0 and could change the partition at the thresholds).
    """
    if isinstance(prompts, torch.Tensor):
        tensor = prompts
    else:
        try:
            if torch.as_tensor(prompts).dtype == torch.bool:
                raise ValueError
            tensor = torch.as_tensor(prompts, dtype=torch.float64)
        except (TypeError, RuntimeError, ValueError) as error:
            raise ValueError(
                "[Foveator.build_leaves]: Expected numeric prompts of shape (K, 2)."
            ) from error
    if tensor.dtype == torch.bool or tensor.is_complex():
        raise ValueError("[Foveator.build_leaves]: Expected numeric prompts.")
    return tensor


class Foveator(torch.nn.Module):
    """
    The Foveator class is a PyTorch module designed to extract and reconstruct foveated images.

    Unlike the original Segment This Thing pattern (a fixed set of concentric grids on a crop
    centered on one prompt), this Foveator tokenizes the WHOLE image with a forest of quadtrees
    whose resolution depends on the distance to the nearest of K >= 1 point prompts. Every leaf
    yields one token, so the number of tokens N depends on the input and is not a model constant.

    The module stores the configuration only: the pattern is built per image by `build_leaves`
    and nothing about the last image is kept between calls.

    Conventions:
    - coordinates and sizes are (x, y) and (width, height); images are (C, H, W), accessed as
      image[:, y, x]; the origin is the top-left corner and intervals are half-open;
    - a point prompt (x, y) is expressed in pixel-index coordinates of the original image: the
      pixel image[:, y, x] is AT (x, y), so an integer prompt coincides with a pixel. Prompts may
      be non-integer; they are never rounded, clipped or rescaled, only translated by the padding;
    - a leaf (x, y, side) is the square [x, x + side) x [y, y + side) of the padded image.
    """

    def __init__(
        self,
        rho: float,
        token_size: int = 16,
        native_radius: float = 32,
        min_k: int = 3,
    ) -> None:
        """
        Initializes the Foveator module, which is used to extract and reconstruct foveated images.

        Parameters:
        - rho (float): The foveal radius as a fraction of the longest side of the original image (Rf = rho * L). Must be finite and > 0.
        - token_size (int): The size of each token in the foveated image (and the side of the smallest leaves).
        - native_radius (float): The radius Rn of the disc around each prompt that is kept at native resolution.
        - min_k (int): The lower bound of k(L); the root cells have side token_size * 2**k.

        Raises:
        - ValueError: If the parameters are out of range, or if they would make the resolution field decrease with the distance.
        """

        super().__init__()

        if isinstance(rho, bool) or not isinstance(rho, (int, float)):
            raise ValueError("[Foveator]: Constructor argument 'rho' must be a number.")
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError(
                "[Foveator]: Constructor argument 'rho' must be finite and > 0."
            )
        if isinstance(token_size, bool) or not isinstance(token_size, int) or token_size < 1:
            raise ValueError(
                "[Foveator]: Constructor argument 'token_size' must be a positive integer."
            )
        if isinstance(min_k, bool) or not isinstance(min_k, int) or min_k < 1:
            raise ValueError(
                "[Foveator]: Constructor argument 'min_k' must be an integer >= 1."
            )
        if not math.isfinite(native_radius) or native_radius < 2 * token_size:
            # The interpolation goes from 2 * token_size to Sf = min(S_global, Rf), with Rf > Rn.
            # It is non-decreasing (as the quadtree criterion requires) only if Sf >= 2 * token_size,
            # which is guaranteed by Rn >= 2 * token_size and min_k >= 1.
            raise ValueError(
                "[Foveator]: Constructor argument 'native_radius' must be finite and >= 2 * token_size."
            )

        self.rho = float(rho)
        self.token_size = token_size
        self.native_radius = float(native_radius)
        self.min_k = min_k

    # ------------------------------------------------------------------ geometry

    def get_metadata(self, image_size: Sequence[int]) -> FoveationMetadata:
        """
        # This function computes the padded domain of an image (it does not depend on the prompts).
        # Input: image_size (width, height) of the ORIGINAL image.
        # Output: FoveationMetadata
        """
        if len(image_size) != 2:
            raise ValueError(
                "[Foveator.get_metadata]: Expected image_size as (width, height)."
            )
        try:
            width, height = (int(v) for v in image_size)
        except (OverflowError, TypeError, ValueError) as error:  # inf, nan, strings...
            raise ValueError(
                "[Foveator.get_metadata]: Expected integer image dimensions."
            ) from error
        if width != image_size[0] or height != image_size[1]:
            raise ValueError(
                "[Foveator.get_metadata]: Expected integer image dimensions."
            )
        if width < 1 or height < 1:
            raise ValueError(
                "[Foveator.get_metadata]: Expected positive image dimensions."
            )

        longest_side = max(width, height)

        # k = max(min_k, ceil(log2(0.1 * L / token_size))), evaluated exactly on integers:
        # ceil(log2(v)) is the smallest k with 2**k >= v, i.e. 10 * token_size * 2**k >= L.
        k = self.min_k
        while _GLOBAL_SCALE_DIVISOR * self.token_size * 2**k < longest_side:
            k += 1
        s_global = self.token_size * 2**k

        padded_width = s_global * math.ceil(width / s_global)
        padded_height = s_global * math.ceil(height / s_global)

        # Symmetric padding; the odd pixel, if any, goes to the right / bottom.
        pad_left = (padded_width - width) // 2
        pad_top = (padded_height - height) // 2

        # L and Rf are computed from the original dimensions, not from the padded ones.
        foveal_radius = self.rho * longest_side
        foveal_scale = max(float(self.token_size), min(float(s_global), foveal_radius))

        return FoveationMetadata(
            width=width,
            height=height,
            padded_width=padded_width,
            padded_height=padded_height,
            pad_left=pad_left,
            pad_top=pad_top,
            pad_right=padded_width - width - pad_left,
            pad_bottom=padded_height - height - pad_top,
            s_global=s_global,
            k=k,
            foveal_radius=foveal_radius,
            foveal_scale=foveal_scale,
        )

    def continuous_scale(self, distance: float, metadata: FoveationMetadata) -> float:
        """
        # This function evaluates the continuous resolution field s_cont at a given distance
        # (in pixels) from the nearest prompt.
        #   token_size                                            if d <= Rn
        #   2*token_size + (Sf - 2*token_size)*(d - Rn)/(Rf - Rn) if Rn < d < Rf
        #   S_global                                              otherwise
        # The jump at the border of the native disc is intentional.
        """
        if distance <= self.native_radius:
            # The native disc has precedence over every other branch.
            return float(self.token_size)
        if distance < metadata.foveal_radius:
            # Reached only if Rf > Rn: when Rf <= Rn the interpolation region is empty
            # and the division by (Rf - Rn) is never evaluated.
            base = 2.0 * self.token_size
            return base + (metadata.foveal_scale - base) * (
                distance - self.native_radius
            ) / (metadata.foveal_radius - self.native_radius)
        return float(metadata.s_global)

    def discrete_scale(self, distance: float, metadata: FoveationMetadata) -> int:
        """
        # This function evaluates the discrete resolution field s_disc at a given distance
        # from the nearest prompt: s_cont is rounded to the nearest admissible side
        # token_size * 2**j (j = 0..k) on the logarithmic scale, ties towards the smaller side,
        # so that the threshold between a and 2a is a * sqrt(2).
        """
        level = round_half_down(
            math.log2(self.continuous_scale(distance, metadata) / self.token_size)
        )
        # token_size <= s_cont <= S_global, so this clamp never changes the theoretical rule:
        # it only protects against floating point excursions at the two ends.
        level = min(max(level, 0), metadata.k)
        return self.token_size * 2**level

    @staticmethod
    def _distance_to_cell(px: float, py: float, x: int, y: int, side: int) -> float:
        # Distance between a prompt and the nearest INTEGER pixel of the cell
        # [x, x + side - 1] x [y, y + side - 1]. The cell is a product of two ranges,
        # so the minimum is reached independently along the two axes.
        dx = _min_axis_distance(px, x, x + side - 1)
        dy = _min_axis_distance(py, y, y + side - 1)
        return math.sqrt(dx * dx + dy * dy)

    def build_leaves(
        self,
        image_size: Sequence[int],
        prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
    ) -> Tuple[torch.Tensor, FoveationMetadata]:
        """
        # This function builds the forest of quadtrees for one image and K >= 1 point prompts.
        # All prompts contribute to ONE shared partition (distance to the nearest prompt).
        # Input:
        # - image_size (width, height): The size of the ORIGINAL image.
        # - prompts (Tensor or sequence of shape [K, 2]): Point prompts (x, y) in pixel-index
        #   coordinates of the original image, 0 <= x <= width - 1 and 0 <= y <= height - 1.
        # Output:
        # - leaves (Tensor of shape [N, 3], int64): rows (x, y, side) in the padded image. Root cells
        #   are visited in raster order and each quadtree depth-first in the order TL, TR, BL, BR.
        # - metadata (FoveationMetadata)
        """
        metadata = self.get_metadata(image_size)

        device = prompts.device if isinstance(prompts, torch.Tensor) else None
        prompts_tensor = _to_prompt_tensor(prompts)
        if prompts_tensor.ndim != 2 or prompts_tensor.shape[1] != 2:
            raise ValueError(
                "[Foveator.build_leaves]: Expected prompts of shape (K, 2) with rows (x, y)."
            )
        if prompts_tensor.shape[0] < 1:
            raise ValueError("[Foveator.build_leaves]: Expected at least one prompt.")
        if not torch.isfinite(prompts_tensor).all():
            raise ValueError("[Foveator.build_leaves]: Expected finite prompts.")

        # Prompts are translated, never rescaled, rounded or clipped.
        padded_prompts = []
        for px, py in prompts_tensor.tolist():
            if not (0 <= px <= metadata.width - 1 and 0 <= py <= metadata.height - 1):
                raise ValueError(
                    f"[Foveator.build_leaves]: Prompt ({px}, {py}) is outside the image "
                    f"(expected 0 <= x <= {metadata.width - 1} and 0 <= y <= {metadata.height - 1})."
                )
            padded_prompts.append((px + metadata.pad_left, py + metadata.pad_top))

        # The field is a non-decreasing function of the distance to the nearest prompt, so its
        # minimum over the pixels of a cell is its value at the pixel nearest to a prompt:
        # no dense padded_width x padded_height map is needed.
        #
        # A prompt that is farther than the foveal radius from a cell (and outside the native
        # disc) gives s_cont = S_global there, which never forces a split, and is at least as
        # far from every sub-cell: it can be dropped for the whole subtree. Each cell is thus
        # compared only with the prompts that can still matter to it, not with all K.
        s_global = metadata.s_global
        stack = [
            (x, y, s_global, padded_prompts)
            for y in range(metadata.padded_height - s_global, -1, -s_global)
            for x in range(metadata.padded_width - s_global, -1, -s_global)
        ]
        leaves = []
        while stack:
            x, y, side, candidates = stack.pop()
            if side > self.token_size and candidates:
                distances = [
                    self._distance_to_cell(px, py, x, y, side) for px, py in candidates
                ]
                split = side > self.discrete_scale(min(distances), metadata)
            else:
                split = False
            if split:
                relevant = [
                    prompt
                    for prompt, distance in zip(candidates, distances)
                    if distance <= self.native_radius or distance < metadata.foveal_radius
                ]
                half = side // 2
                # Pushed in reverse so that they are visited as TL, TR, BL, BR.
                stack += [
                    (x + half, y + half, half, relevant),
                    (x, y + half, half, relevant),
                    (x + half, y, half, relevant),
                    (x, y, half, relevant),
                ]
            else:
                leaves.append((x, y, side))

        num_roots = (metadata.padded_width // s_global) * (
            metadata.padded_height // s_global
        )
        if (
            sum(side * side for _, _, side in leaves)
            != metadata.padded_width * metadata.padded_height
            or (len(leaves) - num_roots) % 3 != 0
        ):
            raise RuntimeError(
                "[Foveator.build_leaves]: The leaves do not partition the padded image."
            )

        return torch.tensor(leaves, dtype=torch.int64, device=device), metadata

    # -------------------------------------------------------------------- pixels

    def preprocess_image(self, image: torch.Tensor) -> torch.Tensor:
        """
        # This function converts an image to float32 RGB in [0, 1] and pads it to the padded domain
        # with the ImageNet mean color (which becomes zero after the external normalization).
        # The image is neither cropped nor resized.
        # Input: image (Tensor of shape [3, H, W]), either
        # - uint8 in [0, 255]: converted to float32 and divided by 255, or
        # - floating point ALREADY in [0, 1]: converted to float32 as is. The range is a contract,
        #   it is not guessed from the data: values outside [0, 1] are rejected, never rescaled.
        # Output: padded image (Tensor of shape [3, Hp, Wp], float32)
        """
        if not image.ndim == 3:
            raise ValueError(
                "[Foveator.preprocess_image]: Expected 3D input Tensor (C, H, W)."
            )
        if image.shape[0] != 3:
            raise ValueError(
                "[Foveator.preprocess_image]: Expected 3-channel image in (C, H, W) layout."
            )

        if image.numel() == 0:
            raise ValueError(
                "[Foveator.preprocess_image]: Expected a non-empty image."
            )

        if image.dtype == torch.uint8:
            image = image.to(torch.float32) / 255.0
        elif image.is_floating_point():
            # One pass: NaN, inf and out-of-range values all fail the comparison.
            if not ((image >= 0) & (image <= 1)).all():
                raise ValueError(
                    "[Foveator.preprocess_image]: Expected finite floating point images in [0, 1]."
                )
            image = image.to(torch.float32)
        else:
            raise ValueError(
                "[Foveator.preprocess_image]: Expected byte or floating point images."
            )

        metadata = self.get_metadata((image.shape[2], image.shape[1]))

        padded_image = (
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=image.device)
            .view(3, 1, 1)
            .repeat(1, metadata.padded_height, metadata.padded_width)
        )
        padded_image[
            :,
            metadata.pad_top : metadata.pad_top + metadata.height,
            metadata.pad_left : metadata.pad_left + metadata.width,
        ] = image
        return padded_image

    def prepare_image(self, image: torch.Tensor) -> PreparedImage:
        """
        # This function does once the work on an image that every tokenization of it repeats:
        # preprocess_image, and the pooling pyramid (each level is computed when first needed and
        # kept). Give the result to forward in place of the image to tokenize the same image with
        # other prompts: the output is the same as with the image itself.
        # Input: image (Tensor of shape [3, H, W]), as for preprocess_image.
        # Output: PreparedImage
        """
        return PreparedImage(
            pyramid=Pyramid(self.preprocess_image(image)),
            width=image.shape[2],
            height=image.shape[1],
        )

    def extract_foveated_image(
        self,
        padded_image: torch.Tensor,
        leaves: torch.Tensor,
        pyramid: Optional[Pyramid] = None,
    ) -> torch.Tensor:
        """
        # This function extracts a set of tokens representing a foveated version of the input image.
        # Tokens are read from a pyramid of 2x2 average poolings: a leaf of side token_size * 2**j
        # is the token_size x token_size window of level j at (x / 2**j, y / 2**j). Leaves of side
        # token_size keep the source pixels; larger leaves hold area averages, in float32.
        # Input:
        # - padded_image (Tensor of shape [3, Hp, Wp], float32): the output of preprocess_image.
        # - leaves (Tensor of shape [N, 3], int64): rows (x, y, side).
        # - pyramid (Pyramid of padded_image, optional): its levels are used and kept, instead of
        #   being computed for this call only (see prepare_image).
        # Output: foveated tokens (Tensor of shape [N, 3, token_size, token_size], float32), in the order of the leaves.
        """
        if not padded_image.ndim == 3:
            raise ValueError(
                "[Foveator.extract_foveated_image]: Expected 3D input Tensor."
            )
        if padded_image.shape[0] != 3:
            raise ValueError(
                "[Foveator.extract_foveated_image]: Expected 3-channel image."
            )
        if padded_image.dtype != torch.float32:
            raise ValueError(
                "[Foveator.extract_foveated_image]: Expected float32 images (see preprocess_image)."
            )
        return self.extract_foveated_planes(padded_image, leaves, pyramid)

    def extract_foveated_planes(
        self,
        planes: torch.Tensor,
        leaves: torch.Tensor,
        pyramid: Optional[Pyramid] = None,
    ) -> torch.Tensor:
        """
        # The same extraction as extract_foveated_image for ANY number of channels C >= 1: the
        # planes are read through the same pyramid with the same leaves, so a plane aligned with
        # the padded image (for example a mask or a validity map) gets exactly the tokens of the image.
        # Input:
        # - planes (Tensor of shape [C, Hp, Wp], float32), already in the padded domain.
        # - leaves (Tensor of shape [N, 3], int64): rows (x, y, side).
        # - pyramid (Pyramid whose level 0 is `planes`, optional): see extract_foveated_image.
        # Output: tokens (Tensor of shape [N, C, token_size, token_size], float32), in the order of the leaves.
        """
        if planes.ndim != 3 or planes.shape[0] < 1:
            raise ValueError(
                "[Foveator.extract_foveated_planes]: Expected a 3D Tensor with at least one channel."
            )
        if planes.dtype != torch.float32:
            raise ValueError(
                "[Foveator.extract_foveated_planes]: Expected float32 planes."
            )
        self._check_leaves(
            "extract_foveated_planes",
            leaves,
            planes.shape[2],
            planes.shape[1],
        )
        if pyramid is None:
            pyramid = Pyramid(planes)  # its levels are dropped after this call
        elif pyramid.levels[0] is not planes:
            raise ValueError(
                "[Foveator.extract_foveated_planes]: Expected the pyramid of these planes."
            )
        padded_image = planes

        device = padded_image.device
        x, y, side = leaves.to(device).unbind(-1)
        stride_by_leaf = side // self.token_size

        tokens = padded_image.new_empty(
            (len(leaves), padded_image.shape[0], self.token_size, self.token_size)
        )
        if len(leaves) == 0:
            return tokens

        offsets = torch.arange(self.token_size, device=device)
        max_stride = int(stride_by_leaf.max())

        # Only the levels up to the coarsest leaf are computed (or taken from the pyramid).
        level = 0
        stride = 1
        while True:
            (indices,) = torch.nonzero(stride_by_leaf == stride, as_tuple=True)
            if len(indices) > 0:
                # The quadtree alignment makes these integer divisions exact.
                rows = (y[indices] // stride).view(-1, 1, 1) + offsets.view(1, -1, 1)
                cols = (x[indices] // stride).view(-1, 1, 1) + offsets.view(1, 1, -1)
                # (C, M, T, T) -> (M, C, T, T)
                tokens[indices] = pyramid[level][:, rows, cols].permute(1, 0, 2, 3)
            if stride >= max_stride:
                break
            level += 1
            stride *= 2

        return tokens

    def get_in_bounds_tokens(
        self, leaves: torch.Tensor, metadata: FoveationMetadata
    ) -> torch.Tensor:
        """
        # This function returns a binary mask indicating which tokens contain at least one pixel of
        # the real image. The test is purely geometric (pixel colors are never inspected) and has no
        # percentage threshold. Invalid leaves are flagged, not removed.
        # Input:
        # - leaves (Tensor of shape [N, 3], int64): rows (x, y, side).
        # - metadata (FoveationMetadata)
        # Output: valid_token_mask (Tensor of shape [N], bool): True = valid.
        """
        self._check_leaves(
            "get_in_bounds_tokens",
            leaves,
            metadata.padded_width,
            metadata.padded_height,
        )
        x, y, side = leaves.unbind(-1)

        in_bounds_width = (
            (x + side).clamp(max=metadata.pad_left + metadata.width)
            - x.clamp(min=metadata.pad_left)
        ).clamp(min=0)
        in_bounds_height = (
            (y + side).clamp(max=metadata.pad_top + metadata.height)
            - y.clamp(min=metadata.pad_top)
        ).clamp(min=0)

        return (in_bounds_width * in_bounds_height) > 0

    def reconstruct(
        self, tokens: torch.Tensor, leaves: torch.Tensor, metadata: FoveationMetadata
    ) -> torch.Tensor:
        """
        # This function reconstructs an image at the original resolution given a set of foveated tokens.
        # Each token is upsampled with nearest-neighbor to the side of its leaf and copied at the
        # coordinates of the leaf; the padding is then cropped away. Values are copied as they are
        # (no sigmoid, threshold, normalization or clamp), so C = 1 logits can be reconstructed too.
        # Input:
        # - tokens (Tensor of shape [N, C, token_size, token_size]), any C and dtype.
        # - leaves (Tensor of shape [N, 3], int64): rows (x, y, side), aligned with the tokens.
        # - metadata (FoveationMetadata)
        # Output: image (Tensor of shape [C, H, W]), same dtype and device as the tokens.
        """
        if not tokens.ndim == 4:
            raise ValueError(
                "[Foveator.reconstruct]: Expected 4D input Tensor (N, C, H, W)."
            )
        if tokens.shape[-2] != self.token_size or tokens.shape[-1] != self.token_size:
            raise ValueError(
                f"[Foveator.reconstruct]: Expected square tokens of size {self.token_size}"
            )
        self._check_leaves(
            "reconstruct", leaves, metadata.padded_width, metadata.padded_height
        )
        if tokens.shape[0] != len(leaves):
            raise ValueError(
                f"[Foveator.reconstruct]: Expected {len(leaves)} tokens, one per leaf"
            )

        reconstructed_image = tokens.new_zeros(
            (tokens.shape[1], metadata.padded_height, metadata.padded_width)
        )

        # Every leaf is written, including the ones made of padding only: the final crop removes them.
        for token, (x, y, side) in zip(tokens, leaves.tolist()):
            scale = side // self.token_size
            reconstructed_image[:, y : y + side, x : x + side] = (
                token.repeat_interleave(scale, -1).repeat_interleave(scale, -2)
            )

        return reconstructed_image[
            :,
            metadata.pad_top : metadata.pad_top + metadata.height,
            metadata.pad_left : metadata.pad_left + metadata.width,
        ]
#initialise reconstruct images, in a typical used config
    def generate_foveated_visualization(
        self, tokens: torch.Tensor, leaves: torch.Tensor, metadata: FoveationMetadata
    ) -> torch.Tensor:
        """
        # Original STT name of the reconstruction, kept as an alias of `reconstruct`. Unlike the
        # original, it needs the leaves and the metadata of the image the tokens come from.
        """
        return self.reconstruct(tokens, leaves, metadata)
#pass the function to the next step
    def forward(
        self,
        image: Union[torch.Tensor, PreparedImage],
        prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
    ) -> FoveationOutput:
        """
        # This function tokenizes ONE image given K >= 1 positive point prompts.
        # Input:
        # - image (Tensor of shape [3, H, W]): uint8 in [0, 255] or floating point in [0, 1]; or the
        #   PreparedImage of such an image (prepare_image), to share its preprocessing and pyramid
        #   between several calls.
        # - prompts (Tensor or sequence of shape [K, 2]): (x, y) in the original image.
        # Output: FoveationOutput(tokens, leaves, valid_mask, metadata), tensors on the device of the image.
        """
        prepared = image if isinstance(image, PreparedImage) else self.prepare_image(image)
        padded_image = prepared.pyramid[0]
        leaves, metadata = self.build_leaves((prepared.width, prepared.height), prompts)
        if padded_image.shape[1:] != (metadata.padded_height, metadata.padded_width):
            raise ValueError(
                "[Foveator.forward]: The image was prepared by a Foveator with another padding rule."
            )
        leaves = leaves.to(padded_image.device)
        return FoveationOutput(
            tokens=self.extract_foveated_image(padded_image, leaves, prepared.pyramid),
            leaves=leaves,
            valid_mask=self.get_in_bounds_tokens(leaves, metadata),
            metadata=metadata,
        )

    def _check_leaves(
        self, caller: str, leaves: torch.Tensor, padded_width: int, padded_height: int
    ) -> None:
        if leaves.ndim != 2 or leaves.shape[1] != 3:
            raise ValueError(
                f"[Foveator.{caller}]: Expected leaves of shape (N, 3) with rows (x, y, side)."
            )
        if leaves.dtype != torch.int64:
            raise ValueError(f"[Foveator.{caller}]: Expected int64 leaves.")
        if len(leaves) == 0:
            return
        x, y, side = leaves.unbind(-1)
        scale = side // self.token_size
        if (
            (side < self.token_size).any()
            or (scale * self.token_size != side).any()
            or (scale & (scale - 1) != 0).any()
        ):
            raise ValueError(
                f"[Foveator.{caller}]: Leaf sides must be {self.token_size} times a power of two."
            )
        if (x % side != 0).any() or (y % side != 0).any():
            raise ValueError(
                f"[Foveator.{caller}]: Leaves must be aligned to multiples of their side."
            )
        if (
            (x < 0).any()
            or (y < 0).any()
            or (x + side > padded_width).any()
            or (y + side > padded_height).any()
        ):
            raise ValueError(
                f"[Foveator.{caller}]: Leaves must lie inside the padded image."
            )
