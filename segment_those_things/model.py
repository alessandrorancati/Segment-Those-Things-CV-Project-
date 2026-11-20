# Adapted from `segment_this_thing/model.py` of Segment This Thing (STT),
# Copyright (c) Meta Platforms, Inc. and affiliates.
# https://github.com/facebookresearch/segment_this_thing
#
# STT is licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# license (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/). This file is an
# adaptation of the original `model.py` and is therefore shared under the same license:
# non-commercial use only, with attribution to Meta. Meta does not endorse this adaptation.
#
# Changes with respect to the original:
# - the two learned positional tables of shape (num_tokens, dim) are replaced by two
#   independent MLPs of the absolute leaf geometry (one in ImageEncoder, one in MaskDecoder);
# - a Prompt Encoder MLP conditions the four base queries (IoU + 3 masks) on every point
#   prompt, so the decoder runs 4 * K queries on ONE shared context;
# - the two-way transformer receives two validity masks (queries and context) and masks
#   whoever provides keys and values in each attention;
# - the number of tokens N and of prompts K is free: `num_tokens` and the `N == 172` check
#   are gone, and no parameter has a shape that depends on N or K.
# MLPBlock, MultiMLP, Block, LayerNorm2d, extend_valid_token_mask and the computation of
# MultiheadCrossAttention are unchanged. No STT checkpoint is loaded: all the parameters are
# newly initialized.
#
# Mask convention: in every public signature of this file True means VALID. The inversion
# happens only where torch.nn.MultiheadAttention wants `key_padding_mask` (True = ignore).

import math
from typing import List, Optional, Tuple, Type

import torch


def extend_valid_token_mask(
    valid_token_mask: Optional[torch.Tensor], num_registers: int
) -> Optional[torch.Tensor]:
    """
    Extends the valid token mask to include the register tokens.

    Parameters:
    - valid_token_mask (B, N): The original valid token mask.

    Returns:
    - extended_valid_token_mask (B, N + R): The extended valid token mask.
    """
    if valid_token_mask is None:
        return None
    return torch.cat(
        [
            valid_token_mask,
            torch.ones(
                valid_token_mask.shape[0],
                num_registers,
                dtype=torch.bool,
                device=valid_token_mask.device,
            ),
        ],
        dim=1,
    )


class MLPBlock(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        act_layer: Type[torch.nn.Module],
    ) -> None:
        super().__init__()
        h = [hidden_dim] * (num_layers - 1)
        self.layers = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.Linear(n, k), act_layer())
            for n, k in zip([input_dim] + h, [hidden_dim] * num_layers)
        )
        self.fc = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.fc(x)


class MultiMLP(torch.nn.Module):
    def __init__(
        self,
        width: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        act_layer: Type[torch.nn.Module],
    ) -> None:
        super().__init__()

        self.layers = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Conv1d(n * width, k * width, 1, groups=width), act_layer()
            )
            for n, k in zip(
                [input_dim] + [hidden_dim] * (num_layers - 1), [hidden_dim] * num_layers
            )
        )
        self.fc = torch.nn.Conv1d(
            hidden_dim * width, output_dim * width, 1, groups=width
        )

    def forward(self, x):
        y = x.flatten(1).unsqueeze(-1)
        for layer in self.layers:
            y = layer(y)
        return self.fc(y).squeeze(-1).unflatten(-1, (x.shape[1], -1))


class Block(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        act_layer: Type[torch.nn.Module],
        mlp_dim: Optional[int] = None,
    ) -> None:
        super().__init__()

        if mlp_dim is None:
            mlp_dim = 4 * dim

        self.norm1 = torch.nn.LayerNorm(dim)
        self.norm2 = torch.nn.LayerNorm(dim)
        self.attn = torch.nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.mlp = MLPBlock(
            input_dim=dim,
            hidden_dim=mlp_dim,
            output_dim=dim,
            num_layers=1,
            act_layer=act_layer,
        )

    def forward(
        self, x: torch.Tensor, invalid_token_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)

        # need_weights=False: same output, but the attention weights are not returned, so
        # torch can use the fused scaled_dot_product_attention kernels instead of
        # materializing the (N, N) weights (memory matters for long token sequences).
        x = self.attn(
            x, x, x, key_padding_mask=invalid_token_mask, need_weights=False
        )[0]
        x = shortcut + x

        x = x + self.mlp(self.norm2(x))
        return x


class ImageEncoder(torch.nn.Module):
    def __init__(
        self,
        num_registers: int,
        patch_size: int,
        depth: int,
        feature_dim: int,
        embedding_dim: int,
        num_heads: int,
        act_layer: Type[torch.nn.Module],
        pos_enc_hidden_dim: int = 128,
    ):
        super().__init__()

        self.patch_emb = torch.nn.Linear(patch_size * patch_size * 3, embedding_dim)

        # Was a learned table (num_tokens, embedding_dim). Now an MLP of the leaf geometry,
        # 3 -> hidden -> hidden -> embedding_dim (in MLPBlock `num_layers` counts the hidden
        # layers, the final linear projection comes on top), shared by all tokens and images.
        self.pos_enc = MLPBlock(
            input_dim=3,
            hidden_dim=pos_enc_hidden_dim,
            output_dim=embedding_dim,
            num_layers=2,
            act_layer=torch.nn.GELU,
        )

        self.reg_tokens = torch.nn.Parameter(torch.randn(num_registers, embedding_dim))

        self.blocks = torch.nn.ModuleList()

        for _ in range(depth):
            self.blocks.append(
                Block(
                    dim=embedding_dim,
                    num_heads=num_heads,
                    act_layer=act_layer,
                )
            )

        self.neck = MLPBlock(
            input_dim=embedding_dim,
            hidden_dim=feature_dim,
            output_dim=feature_dim,
            num_layers=1,
            act_layer=torch.nn.ReLU,
        )

    def forward(
        self,
        foveated_tokens: torch.Tensor,
        geometry: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        - foveated_tokens (B, N, 3, H, W): The input foveated image tokens.
        - geometry (B, N, 3): The already encoded leaf geometry (cx / Wp, cy / Hp, log2(side / 16)).
        - valid_token_mask (B, N): An optional mask indicating which tokens are valid (True = valid).

        Returns:
        - features (B, N, C): The output feature vectors, one per input token
        - register_features (B, R, C): The register feature vectors, one per register token

        The register tokens have no geometry: they do not go through `pos_enc`, they are
        appended after the image tokens and are always valid.
        """
        embedded_tokens = self.patch_emb(foveated_tokens.flatten(2)) + self.pos_enc(
            geometry
        )

        num_registers = self.reg_tokens.shape[0]

        embedded_tokens = torch.cat(
            [
                embedded_tokens,
                self.reg_tokens.unsqueeze(0).expand(embedded_tokens.shape[0], -1, -1),
            ],
            dim=1,
        )

        valid_token_mask = extend_valid_token_mask(valid_token_mask, num_registers)

        # torch.nn.MultiheadAttention: key_padding_mask is True where a key must be IGNORED.
        invalid_token_mask = (
            valid_token_mask.logical_not() if valid_token_mask is not None else None
        )

        transformed_tokens = embedded_tokens
        for block in self.blocks:
            transformed_tokens = block(transformed_tokens, invalid_token_mask)

        features = self.neck(transformed_tokens)

        return features.split([features.shape[1] - num_registers, num_registers], dim=1)


class MultiheadCrossAttention(torch.nn.Module):
    def __init__(self, embedding_dim: int, attention_dim: int, num_heads: int):
        super().__init__()

        self.num_heads = num_heads

        self.q_proj = torch.nn.Linear(embedding_dim, attention_dim)
        self.kv_proj = torch.nn.Linear(embedding_dim, 2 * attention_dim)

        self.out_proj = torch.nn.Linear(attention_dim, embedding_dim)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters:
        - queries (B, Lq, E), context (B, Lk, E): the context provides keys and values.
        - attn_mask (B, 1, Lk): optional boolean validity of the KEYS, True = may be attended
          (the convention of scaled_dot_product_attention, so it is NOT inverted). It becomes
          (B, 1, 1, Lk) below and broadcasts over heads and queries.
        """
        q = self.q_proj(queries)
        k, v = self.kv_proj(context).chunk(2, dim=-1)

        x = (
            torch.nn.functional.scaled_dot_product_attention(
                q.unflatten(-1, (self.num_heads, -1)).permute(0, 2, 1, 3),
                k.unflatten(-1, (self.num_heads, -1)).permute(0, 2, 1, 3),
                v.unflatten(-1, (self.num_heads, -1)).permute(0, 2, 1, 3),
                attn_mask=attn_mask.unsqueeze(1) if attn_mask is not None else None,
            )
            .permute(0, 2, 1, 3)
            .flatten(2)
        )

        projected = self.out_proj(x)

        return projected


class TwoWayAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        act_layer: Type[torch.nn.Module],
        cross_attention_downsample_rate: int,
    ):
        super().__init__()

        self.norm1 = torch.nn.LayerNorm(embedding_dim)
        self.norm2 = torch.nn.LayerNorm(embedding_dim)
        self.norm3 = torch.nn.LayerNorm(embedding_dim)
        self.norm4 = torch.nn.LayerNorm(embedding_dim)

        self.self_attn = torch.nn.MultiheadAttention(
            embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
        )
        self.cross_attn_token_to_image = MultiheadCrossAttention(
            embedding_dim=embedding_dim,
            attention_dim=embedding_dim // cross_attention_downsample_rate,
            num_heads=num_heads,
        )
        self.cross_attn_image_to_token = MultiheadCrossAttention(
            embedding_dim=embedding_dim,
            attention_dim=embedding_dim // cross_attention_downsample_rate,
            num_heads=num_heads,
        )

        self.mlp = MLPBlock(
            input_dim=embedding_dim,
            hidden_dim=mlp_dim,
            output_dim=embedding_dim,
            num_layers=1,
            act_layer=act_layer,
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        valid_query_mask: Optional[torch.Tensor],
        valid_context_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        - query_tokens (B, Lq, C): The queries of all the prompts, Lq = 4 * Kmax.
        - context_tokens (B, N + R, C): The shared context (image tokens, then registers).
        - valid_query_mask (B, Lq): True = query of a valid prompt.
        - valid_context_mask (B, N + R): True = valid context token.

        Each attention is masked with the validity of whoever provides keys and values:
        the queries in the self-attention and in context -> query, the context in
        query -> context. Padded rows are still processed as queries, never as keys.
        """
        shortcut = query_tokens

        query_tokens = self.norm1(query_tokens)

        # The queries of all the valid prompts attend to each other freely. Queries are keys
        # here: torch.nn.MultiheadAttention wants True = ignore, hence the inversion.
        query_tokens = self.self_attn(
            query_tokens,
            query_tokens,
            query_tokens,
            key_padding_mask=valid_query_mask.logical_not()
            if valid_query_mask is not None
            else None,
        )[0]
        shortcut = shortcut + query_tokens

        query_tokens = self.norm2(shortcut)

        # When image tokens are keys, the valid token mask should broadcast across values (dim 1)
        query_tokens = self.cross_attn_token_to_image(
            query_tokens,
            context_tokens,
            attn_mask=valid_context_mask.unsqueeze(1)
            if valid_context_mask is not None
            else None,
        )

        shortcut = shortcut + query_tokens

        query_tokens = self.norm3(shortcut)

        query_tokens = shortcut + self.mlp(query_tokens)

        shortcut = context_tokens

        context_tokens = self.norm4(context_tokens)

        # When image tokens are queries, we don't need to mask out the invalid tokens as their values
        # won't be used anyway. The keys are the prompt queries, though, and the ones of padded
        # prompts must not reach the context: the QUERY validity is the mask here.
        context_tokens = self.cross_attn_image_to_token(
            context_tokens,
            query_tokens,
            attn_mask=valid_query_mask.unsqueeze(1)
            if valid_query_mask is not None
            else None,
        )

        context_tokens = shortcut + context_tokens

        return query_tokens, context_tokens


class TwoWayTransformer(torch.nn.Module):
    def __init__(
        self,
        depth: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        act_layer: Type[torch.nn.Module],
        cross_attention_downsample_rate: int = 2,
    ):
        super().__init__()

        self.layers = torch.nn.ModuleList()

        for _ in range(depth):
            self.layers.append(
                TwoWayAttentionBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    act_layer=act_layer,
                    cross_attention_downsample_rate=cross_attention_downsample_rate,
                )
            )

        self.final_norm = torch.nn.LayerNorm(embedding_dim)
        self.final_attn_token_to_image = MultiheadCrossAttention(
            embedding_dim=embedding_dim,
            attention_dim=embedding_dim // cross_attention_downsample_rate,
            num_heads=num_heads,
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        valid_query_mask: Optional[torch.Tensor],
        valid_context_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters: as in TwoWayAttentionBlock.forward. Both masks go to EVERY block; the
        final query -> context attention updates the queries only and uses the context mask.
        """
        for layer in self.layers:
            query_tokens, context_tokens = layer(
                query_tokens, context_tokens, valid_query_mask, valid_context_mask
            )

        query_tokens = query_tokens + self.final_attn_token_to_image(
            self.final_norm(query_tokens),
            context_tokens,
            attn_mask=valid_context_mask.unsqueeze(1)
            if valid_context_mask is not None
            else None,
        )

        return query_tokens, context_tokens


# From https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/common.py
# Itself from https://github.com/facebookresearch/detectron2/blob/main/detectron2/layers/batch_norm.py
# Itself from https://github.com/facebookresearch/ConvNeXt/blob/d1fa8f6fef0a165b27399986cc2bdacc92777e40/models/convnext.py#L119  # noqa
class LayerNorm2d(torch.nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MaskDecoder(torch.nn.Module):
    def __init__(
        self,
        feature_dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int,
        num_masks: int,
        num_registers: int,
        upsample_dim_reduction_rates: List[int],
        mask_head_hidden_dim: int,
        mask_head_depth: int,
        iou_head_hidden_dim: int,
        iou_head_depth: int,
        transformer_act_layer: Type[torch.nn.Module] = torch.nn.ReLU,
        upsample_act_layer: Type[torch.nn.Module] = torch.nn.GELU,
        head_act_layer: Type[torch.nn.Module] = torch.nn.ReLU,
        cross_attention_downsample_rate: int = 2,
        pos_enc_hidden_dim: int = 128,
        prompt_enc_hidden_dim: int = 128,
        prompt_as_token: bool = False,
        per_prompt_decoding: bool = False,
        shared_mlp_position: bool = False,
    ):
        super().__init__()

        if prompt_as_token != per_prompt_decoding:
            raise ValueError(
                "prompt_as_token and per_prompt_decoding go together: the prompt is a fifth token and the "
                "decoder runs once per prompt"
            )
        self.shared_mlp_position = shared_mlp_position
        self.prompt_as_token = prompt_as_token
        self.per_prompt_decoding = per_prompt_decoding

        # The four base queries, shared by all the prompts.
        self.iou_token = torch.nn.Parameter(torch.randn(feature_dim))

        self.mask_tokens = torch.nn.Parameter(torch.randn(num_masks, feature_dim))

        self.reg_enc = torch.nn.Parameter(torch.randn(num_registers, feature_dim))

        if shared_mlp_position:
            # One MLP of (x, y, level), 3 -> hidden -> hidden -> feature_dim, with the SAME weights
            # for the tokens of the context (their leaf geometry) and for the prompts (level 0: a point
            # always falls in a leaf of side 16). The scale is an input, so no table of scales is needed.
            self.position_mlp = MLPBlock(
                input_dim=3,
                hidden_dim=pos_enc_hidden_dim,
                output_dim=feature_dim,
                num_layers=2,
                act_layer=torch.nn.GELU,
            )
        else:
            # Was a learned table (num_tokens, feature_dim). Now an MLP of the leaf geometry,
            # 3 -> hidden -> hidden -> feature_dim. It sees the same geometry as
            # ImageEncoder.pos_enc but has its own parameters.
            self.pos_enc = MLPBlock(
                input_dim=3,
                hidden_dim=pos_enc_hidden_dim,
                output_dim=feature_dim,
                num_layers=2,
                act_layer=torch.nn.GELU,
            )

            # New: 2 -> hidden -> hidden -> feature_dim, shared by all prompts and images.
            self.prompt_encoder = MLPBlock(
                input_dim=2,
                hidden_dim=prompt_enc_hidden_dim,
                output_dim=feature_dim,
                num_layers=2,
                act_layer=torch.nn.GELU,
            )

        self.transformer = TwoWayTransformer(
            depth=depth,
            embedding_dim=feature_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            act_layer=transformer_act_layer,
            cross_attention_downsample_rate=cross_attention_downsample_rate,
        )

        self.output_upscaling = torch.nn.Sequential()
        previous_dim_reduction_rate = 1
        for idx, dim_reduction_rate in enumerate(upsample_dim_reduction_rates):
            self.output_upscaling.append(
                torch.nn.ConvTranspose2d(
                    feature_dim // previous_dim_reduction_rate,
                    feature_dim // dim_reduction_rate,
                    kernel_size=2,
                    stride=2,
                )
            )
            if idx < (len(upsample_dim_reduction_rates) - 1):
                self.output_upscaling.append(
                    LayerNorm2d(feature_dim // dim_reduction_rate)
                )
            self.output_upscaling.append(upsample_act_layer())

            previous_dim_reduction_rate = dim_reduction_rate

        self.mask_heads = MultiMLP(
            width=num_masks,
            input_dim=feature_dim,
            hidden_dim=mask_head_hidden_dim,
            output_dim=feature_dim // upsample_dim_reduction_rates[-1],
            num_layers=mask_head_depth - 1,
            act_layer=head_act_layer,
        )

        self.iou_prediction_head = MLPBlock(
            input_dim=feature_dim,
            hidden_dim=iou_head_hidden_dim,
            output_dim=num_masks,
            num_layers=iou_head_depth - 1,
            act_layer=head_act_layer,
        )

    def forward(
        self,
        image_features: torch.Tensor,
        register_features: torch.Tensor,
        geometry: torch.Tensor,
        prompts: torch.Tensor,
        valid_token_mask: Optional[torch.Tensor],
        valid_prompt_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters:
        - image_features (B, N, C): The input image features.
        - register_features (B, R, C): The input register features.
        - geometry (B, N, 3): The already encoded leaf geometry (the same given to the encoder).
        - prompts (B, K, 2): The already normalized point prompts (px / Wp, py / Hp).
        - valid_token_mask (B, N): An optional boolean mask indicating which tokens are valid.
        - valid_prompt_mask (B, K): An optional boolean mask indicating which prompts are valid.

        Returns:
        - segmentation logit tokens (B, K, M, N, H, W): The output foveated segmentation logit
          tokens, M = num_masks candidates for each prompt.
        - iou predictions (B, K, M): The output IoU prediction logits.
        """

        # (1 + M, C): the roles of the queries of one prompt, in the order [IoU, mask_1..mask_M].
        base_queries = torch.cat([self.iou_token.unsqueeze(0), self.mask_tokens], dim=0)
        num_outputs = base_queries.shape[0]
        # L4-MLP adds a fifth token to the group of every prompt: [IoU, mask_1..mask_M, prompt].
        num_roles = num_outputs + 1 if self.prompt_as_token else num_outputs
        b, k = prompts.shape[:2]

        # Every prompt specializes the SAME base by adding its embedding to all the roles:
        # (1, 1, 1 + M, C) + (B, K, 1, C) -> (B, K, 1 + M, C) -> (B, K * (1 + M), C).
        # The queries are computed here, they are not parameters.
        if self.shared_mlp_position:
            prompt_embeddings = self.position_mlp(
                torch.cat([prompts, torch.zeros_like(prompts[..., :1])], dim=-1)
            )
        else:
            prompt_embeddings = self.prompt_encoder(prompts)
        if self.prompt_as_token:
            # The prompt is a token of its own, holding only its position (and scale 0); the output
            # tokens start as the plain learned vectors and learn the prompt through the attention.
            query_tokens = torch.cat(
                [
                    base_queries.to(prompt_embeddings.dtype)[None, None].expand(b, k, -1, -1),
                    prompt_embeddings[:, :, None, :],
                ],
                dim=2,
            ).flatten(1, 2)
        else:
            query_tokens = (
                base_queries[None, None, :, :] + prompt_embeddings[:, :, None, :]
            ).flatten(1, 2)

        # Same order as the flatten above: the roles of one prompt are consecutive.
        valid_query_mask = (
            valid_prompt_mask.repeat_interleave(num_roles, dim=1)
            if valid_prompt_mask is not None
            else None
        )

        if self.shared_mlp_position:
            token_position = self.position_mlp(geometry)
        else:
            token_position = self.pos_enc(geometry)

        # The position is added once, here. The registers have no geometry: they get reg_enc.
        context_tokens = torch.cat(
            [
                image_features + token_position,
                register_features + self.reg_enc.unsqueeze(0),
            ],
            dim=1,
        )

        valid_context_mask = extend_valid_token_mask(
            valid_token_mask, register_features.shape[1]
        )

        n = image_features.shape[1]

        if self.per_prompt_decoding:
            # The decoder runs once per prompt, on its own copy of the context, as if
            # every prompt were a separate image of the batch. (B, K * R, C) -> (B * K, R, C) for the
            # queries, (B, N + R, C) -> (B * K, N + R, C) for the context, its position and its mask.
            # The copies start identical and diverge because each one is updated only by the five
            # tokens of its prompt: the output of a prompt cannot depend on the other prompts.
            # No query validity mask: the copy of a padded prompt only ever sees itself, it stays
            # finite and nothing else reads it (a mask would leave its image -> token rows empty).
            def to_prompts(x):
                return x.unflatten(1, (k, num_roles)).flatten(0, 1)

            def copies(x):
                return x.repeat_interleave(k, dim=0)

            query_tokens, context_tokens = self.transformer(
                to_prompts(query_tokens),
                copies(context_tokens),
                None,
                copies(valid_context_mask) if valid_context_mask is not None else None,
            )
            query_tokens = query_tokens.unflatten(0, (b, k))[:, :, :num_outputs]
            image_tokens = context_tokens[:, :n, :].unflatten(0, (b, k))  # (B, K, N, C)
        else:
            # One shared context (B, N + R, C), updated jointly by the queries of all the prompts.
            query_tokens, context_tokens = self.transformer(
                query_tokens,
                context_tokens,
                valid_query_mask,
                valid_context_mask,
            )

            # (B, K * (1 + M), C) -> (B, K, 1 + M, C)
            query_tokens = query_tokens.unflatten(1, (k, num_roles))

            image_tokens = context_tokens[:, :n, :]

        # add H, W dimensions to end, flatten batch and token (B, N, E) -> (BN, E, H, W)
        # (per-prompt decoding: the leading axes are (B, K, N), the upscaling is done once per prompt.)
        lead = image_tokens.shape[:-1]
        upscaled_embedding = image_tokens.reshape(-1, image_tokens.shape[-1], 1, 1)

        upscaled_embedding = self.output_upscaling(upscaled_embedding).unflatten(0, lead)

        # The M mask heads are shared by the prompts: batch and prompt axes are merged only
        # for this call, (B, K, M, C) -> (BK, M, C) -> (BK, M, E) -> (B, K, M, E).
        mask_head_out = self.mask_heads(query_tokens[:, :, 1:, :].flatten(0, 1)).unflatten(
            0, (b, k)
        )

        # The upscaled tokens are computed once per token, not once per prompt (L4: once per
        # prompt, each prompt with its own).
        masks = torch.einsum(
            "bjae,bjnehw->bjanhw" if self.per_prompt_decoding else "bjae,bnehw->bjanhw",
            mask_head_out,
            upscaled_embedding,
        )

        # One IoU head, applied to the IoU query of every prompt: (B, K, C) -> (B, K, M).
        iou_prediction = self.iou_prediction_head(query_tokens[:, :, 0, :])

        return masks, iou_prediction


class SegmentThoseThings(torch.nn.Module):
    """
    A neural network module implementing the Segment Those Things model (adapted from Segment This Thing),
    for a variable number of multi-foveal quadtree tokens and to K >= 1 point prompts per image.

    Attributes:
    - num_registers (int): Number of register tokens used in addition to image patch tokens.
    - patch_size (int): The size of the input image patches.
    - encoder_depth (int): The number of Transformer layers in the image encoder.
    - encoder_embedding_dim (int): The embedding dimenson of the image encoder.
    - encoder_num_heads (int): The number of attention heads in each layer of the image encooder.
    - feature_dim (int): The output size of the image encoder. Each input token is represented by a vector of length `feature_dim` which is computed by linear projection of the final Transformer layers output, and thus may differ from the embedding dimension.
    - decoder_depth (int): The number of bidirectional Transformer layers in the mask decoder.
    - decoder_num_heads (int): The number of attention heads in each layer of the mask decoder.
    - decoder_upsample_dim_reduction_rates (List[int]): The mask decoder performs N doublings of the segmentation resolution (via deconvolution) where N is the length of this list. The values in the list determine the number of features in the output of each upsampling, specified as a ratio w.r.t. the number of input features (equal to `feature_dim`).
    - decoder_mask_head_hidden_dim (int): The dimensionality of hidden layers in the mask head MLP.
    - decoder_mask_head_depth (int): The depth of the mask head MLP.
    - decoder_mlp_dim (int): The feedforward dimension in bidirectional Transformer layers in the mask decoder.
    - decoder_iou_head_depth (int): The depth of the IoU prediction head MLP.
    - decoder_iou_head_hidden_dim (int): The hidden dimension for the IoU prediction head MLP.
    - num_masks (int): The number of masks to predict for each prompt.
    - geometry_mlp_hidden_dim (int): The hidden dimension of the three new MLPs (the two positional encoders and the prompt encoder).
    - decoder_shared_mlp_position (bool): ONE learned MLP of (x, y, level) gives the position of the tokens of the context and of the prompts (level 0), with the same weights.
    - decoder_prompt_as_token (bool): (goes with decoder_per_prompt_decoding) the prompt is a fifth token of the group of each prompt, [IoU, masks, prompt], instead of being added to the four output tokens, and the self-attention of the queries is restricted to the group of each prompt.
    - decoder_per_prompt_decoding (bool): (goes with decoder_prompt_as_token) the decoder runs once per prompt on its own copy of the context, so the output of a prompt does not depend on the other prompts. The memory of the output grows with K x N.

    The number of tokens is not a parameter of the network any more (`num_tokens` was removed).
    """

    def __init__(
        self,
        num_registers: int,
        patch_size: int,
        encoder_depth: int,
        encoder_embedding_dim: int,
        encoder_num_heads: int,
        feature_dim: int,
        decoder_depth: int,
        decoder_num_heads: int,
        decoder_upsample_dim_reduction_rates: List[int],
        decoder_mask_head_hidden_dim: int,
        decoder_mask_head_depth: int,
        decoder_mlp_dim: int = 2048,
        decoder_iou_head_depth: int = 3,
        decoder_iou_head_hidden_dim: int = 256,
        num_masks: int = 3,
        geometry_mlp_hidden_dim: int = 128,
        decoder_prompt_as_token: bool = False,
        decoder_per_prompt_decoding: bool = False,
        decoder_shared_mlp_position: bool = False,
    ):
        super().__init__()

        self.patch_size = patch_size

        self.image_encoder = ImageEncoder(
            num_registers=num_registers,
            patch_size=patch_size,
            depth=encoder_depth,
            feature_dim=feature_dim,
            embedding_dim=encoder_embedding_dim,
            num_heads=encoder_num_heads,
            act_layer=torch.nn.ReLU,
            pos_enc_hidden_dim=geometry_mlp_hidden_dim,
        )

        self.mask_decoder = MaskDecoder(
            feature_dim=feature_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_dim=decoder_mlp_dim,
            num_masks=num_masks,
            num_registers=num_registers,
            upsample_dim_reduction_rates=decoder_upsample_dim_reduction_rates,
            mask_head_hidden_dim=decoder_mask_head_hidden_dim,
            mask_head_depth=decoder_mask_head_depth,
            iou_head_depth=decoder_iou_head_depth,
            iou_head_hidden_dim=decoder_iou_head_hidden_dim,
            pos_enc_hidden_dim=geometry_mlp_hidden_dim,
            prompt_enc_hidden_dim=geometry_mlp_hidden_dim,
            prompt_as_token=decoder_prompt_as_token,
            per_prompt_decoding=decoder_per_prompt_decoding,
            shared_mlp_position=decoder_shared_mlp_position,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        geometry: torch.Tensor,
        prompts: torch.Tensor,
        valid_token_mask: torch.Tensor,
        valid_prompt_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given foveated image tokens, their geometry and K point prompts, return the foveated
        segmentation tokens of every prompt. The number of tokens N and of prompts K is free
        and may change from call to call; the width and height of the patches must match the
        `patch_size` parameter. In both masks True means VALID: padded tokens and padded
        prompts are processed but never attended to by the valid ones.

        All the inputs are expected to be already prepared, once, outside the model: tokens
        normalized with the ImageNet mean / std, geometry and prompts normalized with the
        padded size (Wp, Hp) of their own image. Padded rows must hold finite values.

        The output segmentation is also foveated, with the same number of tokens as the input.
        They are logits (before sigmoid), and there will be M segmentation masks for each
        prompt, where M corresponds to the `num_masks` parameter passed to the constructor.
        All the candidates are returned: selecting the best one, thresholding and
        reconstructing the image are up to the caller. The outputs of padded prompts and
        padded tokens are meaningless and must be ignored: mask logits are valid where
        valid_prompt_mask[b, j] & valid_token_mask[b, i], IoU scores where valid_prompt_mask[b, j].

        Parameters:
        - tokens (B, N, 3, H, W): The input foveated image tokens.
        - geometry (B, N, 3): For the leaf (x, y, side): ((x + side / 2) / Wp, (y + side / 2) / Hp, log2(side / 16)).
        - prompts (B, K, 2): For the padded point (px, py): (px / Wp, py / Hp).
        - valid_token_mask (B, N): A boolean mask indicating which tokens are valid.
        - valid_prompt_mask (B, K): A boolean mask indicating which prompts are valid. Every image needs at least one valid prompt.

        Returns:
        - segmentation logit tokens (B, K, M, N, H, W): The output foveated segmentation logit tokens.
        - iou predictions (B, K, M): The output IoU prediction logits.
        """
        if tokens.ndim != 5:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected 5D foveated token input (B, N, C, H, W)"
            )
        if geometry.ndim != 3 or geometry.size(-1) != 3:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected 3D geometry input (B, N, 3)"
            )
        if prompts.ndim != 3 or prompts.size(-1) != 2:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected 3D prompt input (B, K, 2)"
            )
        if valid_token_mask.ndim != 2:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected 2D valid token mask (B, N)"
            )
        if valid_prompt_mask.ndim != 2:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected 2D valid prompt mask (B, K)"
            )
        if valid_token_mask.dtype != torch.bool:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected boolean valid token mask"
            )
        if valid_prompt_mask.dtype != torch.bool:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected boolean valid prompt mask"
            )

        if tokens.size(-1) != self.patch_size or tokens.size(-2) != self.patch_size:
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected foveated token input to have patch size {self.patch_size}, got {tokens.size(-1)}x{tokens.size(-2)}"
            )
        if tokens.size(-3) != 3:
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected foveated token input to have 3 channels, got {tokens.size(-3)}"
            )

        # The number of tokens is free; what must agree is the (B, N) and (B, K) layout.
        if (
            geometry.shape[:2] != tokens.shape[:2]
            or valid_token_mask.shape != tokens.shape[:2]
        ):
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected tokens, geometry and valid token mask to share (B, N), got {tuple(tokens.shape[:2])}, {tuple(geometry.shape[:2])} and {tuple(valid_token_mask.shape)}"
            )
        if valid_prompt_mask.shape != prompts.shape[:2]:
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected prompts and valid prompt mask to share (B, K), got {tuple(prompts.shape[:2])} and {tuple(valid_prompt_mask.shape)}"
            )
        if prompts.size(0) != tokens.size(0):
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected the same batch size for tokens and prompts, got {tokens.size(0)} and {prompts.size(0)}"
            )
        if tokens.size(0) < 1 or tokens.size(1) < 1:
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected at least one image and one token"
            )

        inputs = (tokens, geometry, prompts, valid_token_mask, valid_prompt_mask)
        if any(t.device != tokens.device for t in inputs):
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected all the inputs on the same device"
            )
        if not tokens.is_floating_point() or not (
            tokens.dtype == geometry.dtype == prompts.dtype
        ):
            raise ValueError(
                f"[SegmentThoseThings.forward]: Expected tokens, geometry and prompts of the same floating point type, got {tokens.dtype}, {geometry.dtype} and {prompts.dtype}"
            )
        # Value checks. Each Python `if` on a tensor is a host-device synchronization, so the
        # conditions are combined and read back once; the message is chosen only on failure.
        # Padded rows are included in the finiteness check: masking keeps them out of the
        # attention, not out of the arithmetic, and a NaN there would not stay confined.
        # An image without valid prompts would give attentions whose keys are all masked out:
        # there is no agreed behaviour for it, so it is rejected (this also covers K = 0).
        all_finite = (
            torch.isfinite(tokens).all()
            & torch.isfinite(geometry).all()
            & torch.isfinite(prompts).all()
        )
        all_have_prompts = valid_prompt_mask.any(dim=1).all()
        if not bool(all_finite & all_have_prompts):
            if not bool(all_finite):
                raise ValueError(
                    "[SegmentThoseThings.forward]: Expected finite tokens, geometry and prompts (padded rows included)"
                )
            raise ValueError(
                "[SegmentThoseThings.forward]: Expected at least one valid prompt for every image"
            )

        # The encoder does not see the prompts.
        image_features, register_features = self.image_encoder(
            tokens, geometry, valid_token_mask
        )

        return self.mask_decoder(
            image_features,
            register_features,
            geometry,
            prompts,
            valid_token_mask,
            valid_prompt_mask,
        )


# The builders keep the original configurations. `num_tokens` is gone: N and K come from the
# tensors given to forward. No checkpoint is loaded, the parameters are newly initialized.
def build_segment_those_things(
    token_size: int,
    encoder_depth: int,
    encoder_embedding_dim: int,
    encoder_num_heads: int,
    decoder_prompt_as_token: bool = False,
    decoder_per_prompt_decoding: bool = False,
    decoder_shared_mlp_position: bool = False,
) -> SegmentThoseThings:
    return SegmentThoseThings(
        num_registers=1,
        patch_size=token_size,
        encoder_depth=encoder_depth,
        encoder_embedding_dim=encoder_embedding_dim,
        encoder_num_heads=encoder_num_heads,
        decoder_depth=2,
        decoder_num_heads=8,
        decoder_upsample_dim_reduction_rates=[2, 4, 8, 8],
        decoder_mask_head_hidden_dim=256,
        decoder_mask_head_depth=3,
        feature_dim=256,
        num_masks=3,
        decoder_prompt_as_token=decoder_prompt_as_token,
        decoder_per_prompt_decoding=decoder_per_prompt_decoding,
        decoder_shared_mlp_position=decoder_shared_mlp_position,
    )


def build_segment_those_things_b(
    token_size: int = 16,
    decoder_prompt_as_token: bool = False,
    decoder_per_prompt_decoding: bool = False,
    decoder_shared_mlp_position: bool = False,
) -> SegmentThoseThings:
    return build_segment_those_things(
        decoder_prompt_as_token=decoder_prompt_as_token,
        decoder_per_prompt_decoding=decoder_per_prompt_decoding,
        decoder_shared_mlp_position=decoder_shared_mlp_position,
        token_size=token_size,
        encoder_depth=12,
        encoder_embedding_dim=768,
        encoder_num_heads=12,
    )


def build_segment_those_things_l(
    token_size: int = 16,
    decoder_prompt_as_token: bool = False,
    decoder_per_prompt_decoding: bool = False,
    decoder_shared_mlp_position: bool = False,
) -> SegmentThoseThings:
    return build_segment_those_things(
        decoder_prompt_as_token=decoder_prompt_as_token,
        decoder_per_prompt_decoding=decoder_per_prompt_decoding,
        decoder_shared_mlp_position=decoder_shared_mlp_position,
        token_size=token_size,
        encoder_depth=24,
        encoder_embedding_dim=1024,
        encoder_num_heads=16,
    )


def build_segment_those_things_h(
    token_size: int = 16,
    decoder_prompt_as_token: bool = False,
    decoder_per_prompt_decoding: bool = False,
    decoder_shared_mlp_position: bool = False,
) -> SegmentThoseThings:
    return build_segment_those_things(
        decoder_prompt_as_token=decoder_prompt_as_token,
        decoder_per_prompt_decoding=decoder_per_prompt_decoding,
        decoder_shared_mlp_position=decoder_shared_mlp_position,
        token_size=token_size,
        encoder_depth=32,
        encoder_embedding_dim=1280,
        encoder_num_heads=16,
    )
