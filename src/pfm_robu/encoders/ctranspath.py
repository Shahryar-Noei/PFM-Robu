"""Original CTransPath convolutional stem, adapted to timm 1.x NHWC stages.

Architecture: https://github.com/Xiyue-Wang/TransPath/blob/main/ctran.py
Upstream TransPath code is GPL-3.0, and so is this file (an exception to the repository's
CC BY 4.0 licence). Checkpoint tensors are not modified other than timm's documented legacy
Swin key conversion and removal of fixed buffers.
"""

import torch.nn as nn
from timm.layers import to_2tuple
from timm.models.swin_transformer import SwinTransformer, checkpoint_filter_fn


class ConvStem(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        norm_layer=None,
        strict_img_size=True,
        output_fmt="NHWC",
        **kwargs,
    ):
        super().__init__()
        if patch_size != 4 or embed_dim % 8 or in_chans != 3 or output_fmt != "NHWC":
            raise ValueError("CTransPath requires RGB, patch_size=4 and NHWC stage inputs")
        self.img_size = to_2tuple(img_size)
        self.grid_size = tuple(size // patch_size for size in self.img_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        stem = []
        channels = in_chans
        width = embed_dim // 8
        for _ in range(2):
            stem.extend(
                [
                    nn.Conv2d(channels, width, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
            )
            channels, width = width, width * 2
        stem.append(nn.Conv2d(channels, embed_dim, kernel_size=1))
        self.proj = nn.Sequential(*stem)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        if tuple(x.shape[-2:]) != self.img_size:
            raise ValueError(f"CTransPath expects {self.img_size}, got {tuple(x.shape[-2:])}")
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


def create_ctranspath(state):
    model = SwinTransformer(img_size=224, embed_layer=ConvStem, num_classes=0)
    model.load_state_dict(checkpoint_filter_fn(state, model), strict=True)
    return model
