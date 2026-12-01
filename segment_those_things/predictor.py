# Adapted from `segment_this_thing/predictor.py` of Segment This Thing (STT),
# Copyright (c) Meta Platforms, Inc. and affiliates.
# https://github.com/facebookresearch/segment_this_thing
#
# STT is licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# license (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/). This file is an
# adaptation of the original `SegmentThisThingPredictor` and is therefore shared under the
# same license: non-commercial use only, with attribution to Meta. Meta does not endorse this
# adaptation.
#
# Changes with respect to the original: the 1280 x 1280
# crop around one prompt is gone (the Foveator tokenizes the whole image), K >= 1 prompts are
# accepted, and the geometry of the leaves and the prompts are prepared here for the model.
# As in the original, the predictor stops at the model outputs: selecting a candidate,
# reconstruction, sigmoid and threshold are up to the caller (see `demo.py`).

from typing import NamedTuple, Sequence, Tuple, Union

import torch

from .adaptive_multi_foveation import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FoveationOutput,
    Foveator,
    PreparedImage,
)
from .model import SegmentThoseThings


class Prediction(NamedTuple):
    """
    Result of `SegmentThoseThingsPredictor.get_prediction`, for one image with K prompts.

    - mask_logits (K, M, N, T, T): foveated logits (before sigmoid), M candidates per prompt.
    - iou_scores (K, M): predicted IoU of every candidate.
    - foveation: the Foveator output of the image (tokens, leaves, valid_mask, metadata).
      Leaves and metadata are what `Foveator.reconstruct` needs to rebuild a mask.
    """

    mask_logits: torch.Tensor
    iou_scores: torch.Tensor
    foveation: FoveationOutput


class SegmentThoseThingsPredictor:
    def __init__(self, model: SegmentThoseThings, foveator: Foveator):
        self.model = model
        self.foveator = foveator

    @torch.no_grad()
    def prepare_inputs(
        self,
        image: Union[torch.Tensor, PreparedImage],
        prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
    ) -> Tuple[tuple, FoveationOutput]:
        """
        Everything that happens before the model: tokenization of the image, normalization, geometry of the leaves
        and normalized prompts, with a batch of one. Returns the five positional arguments of the model and the
        Foveator output. `get_prediction` is this plus the model call.
        """
        foveation = self.foveator(image, prompts)
        metadata = foveation.metadata
        device = foveation.tokens.device

        # ImageNet normalization, once (the Foveator returns floats in [0, 1]).
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
        tokens = (foveation.tokens - mean) / std

        # Leaf geometry: ((x + side / 2) / Wp, (y + side / 2) / Hp, log2(side / token_size)),
        # with the padded size of THIS image.
        x, y, side = foveation.leaves.to(torch.float32).unbind(-1)
        geometry = torch.stack(
            [
                (x + side / 2) / metadata.padded_width,
                (y + side / 2) / metadata.padded_height,
                torch.log2(side / self.foveator.token_size),
            ],
            dim=-1,
        )

        # Prompts: original coordinates -> padded canvas (the offset is applied here, once;
        # the Foveator translates its own copy) -> normalized by the padded size.
        prompts = torch.as_tensor(prompts, dtype=torch.float64, device=device)
        offset = torch.tensor(
            [metadata.pad_left, metadata.pad_top], dtype=torch.float64, device=device
        )
        size = torch.tensor(
            [metadata.padded_width, metadata.padded_height],
            dtype=torch.float64,
            device=device,
        )
        normalized_prompts = ((prompts + offset) / size).to(torch.float32)

        inputs = (
            tokens.unsqueeze(0),
            geometry.unsqueeze(0),
            normalized_prompts.unsqueeze(0),
            foveation.valid_mask.unsqueeze(0),
            torch.ones(1, len(prompts), dtype=torch.bool, device=device),
        )
        return inputs, foveation

    @torch.no_grad()
    def get_prediction(
        self,
        image: Union[torch.Tensor, PreparedImage],
        prompts: Union[torch.Tensor, Sequence[Sequence[float]]],
    ) -> Prediction:
        """
        Parameters:
        - image (3, H, W): uint8 in [0, 255] or floating point in [0, 1] (the Foveator's contract);
          or its `Foveator.prepare_image`, to share the work on the image between several calls
          (same result).
        - prompts (K, 2): K >= 1 points (x, y) in the original image, pixel-index coordinates.

        The model and the image must be on the same device. The candidates are all returned.
        """
        inputs, foveation = self.prepare_inputs(image, prompts)
        mask_logits, iou_scores = self.model(*inputs)
        return Prediction(mask_logits.squeeze(0), iou_scores.squeeze(0), foveation)
