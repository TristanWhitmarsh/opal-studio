"""HoverFast's network: a multi-scale U-Net with HoVer-Net's two output heads.

Vendored from https://github.com/choosehappy/HoverFast (hoverfast/models/hoverfast.py,
commit 0cffe7f), with the type hints and docstrings shortened. The layers, their
names and their order are unchanged, so HoverFast's published weights load into
it as they are. Changes for Opal Studio are marked "Opal Studio:" in comments.

Copyright (c) 2024, Andrew Janowczyk. All rights reserved.
Licensed under the BSD 3-Clause License (see LICENSE for details).
Adapted by HoverFast from https://discuss.pytorch.org/t/unet-implementation/426
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class HoverFast(nn.Module):
    """HoVer-Net's outputs on a U-Net with MSU-Net's convolution blocks.

    forward(x) returns (logits, maps): logits (N, n_classes, H, W), background /
    nucleus; maps (N, 2, H, W), the horizontal and vertical distance maps that
    separate touching nuclei.
    """

    def __init__(self, in_channels=1, n_classes=2, depth=5, wf=6, padding=False,
                 batch_norm=False, up_mode="upconv", conv_block="msunet"):
        super().__init__()
        assert up_mode in ("upconv", "upsample")
        assert conv_block in ("unet", "msunet")
        self.padding = padding
        self.depth = depth
        prev_channels = in_channels
        self.down_path = nn.ModuleList()
        for i in range(depth):
            self.down_path.append(
                (MSUNetConvBlock if conv_block == "msunet" else UNetConvBlock)(
                    prev_channels, 2 ** (wf + i), padding, batch_norm))
            prev_channels = 2 ** (wf + i)

        temp = prev_channels

        self.up_path = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            self.up_path.append(UNetUpBlock(prev_channels, 2 ** (wf + i), up_mode, padding, batch_norm, conv_block))
            prev_channels = 2 ** (wf + i)

        self.last = nn.Conv2d(prev_channels, n_classes, kernel_size=1)

        prev_channels = temp

        self.up_path_m = nn.ModuleList()
        for i in reversed(range(depth - 1)):
            self.up_path_m.append(UNetUpBlock(prev_channels, 2 ** (wf + i), up_mode, padding, batch_norm, conv_block))
            prev_channels = 2 ** (wf + i)

        self.last_m = nn.Conv2d(prev_channels, 2, kernel_size=1)

    def forward(self, x):
        blocks = []
        for i, down in enumerate(self.down_path):
            x = down(x)
            if i != len(self.down_path) - 1:
                blocks.append(x)
                x = F.max_pool2d(x, 2)

        y = x.clone()

        for i, up in enumerate(self.up_path_m):
            y = up(y, blocks[-i - 1])

        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])

        return self.last(x), self.last_m(y)


class UNetConvBlock(nn.Module):
    """Two convolutions with ReLU, each optionally followed by BatchNorm."""

    def __init__(self, in_size, out_size, padding, batch_norm, kernel=3):
        super().__init__()
        block = []

        block.append(nn.Conv2d(in_size, out_size, kernel_size=kernel, padding=int(padding)))
        if batch_norm:
            block.append(nn.BatchNorm2d(out_size))
        block.append(nn.ReLU())

        block.append(nn.Conv2d(out_size, out_size, kernel_size=kernel, padding=int(padding)))
        if batch_norm:
            block.append(nn.BatchNorm2d(out_size))
        block.append(nn.ReLU())

        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class MSUNetConvBlock(nn.Module):
    """MSU-Net's block: 3x3 and 7x7 paths side by side, joined by a 1x1 convolution."""

    def __init__(self, ch_in, ch_out, padding, batch_norm):
        super().__init__()
        self.conv_3 = UNetConvBlock(ch_in, ch_out, padding, batch_norm, kernel=3)
        self.conv_7 = UNetConvBlock(ch_in, ch_out, 3 * padding, batch_norm, kernel=7)
        self.conv = nn.Conv2d(ch_out * 2, ch_out, kernel_size=1)

    def forward(self, x):
        x3 = self.conv_3(x)
        x7 = self.conv_7(x)
        x = torch.cat((x3, x7), dim=1)
        return self.conv(x)


class UNetUpBlock(nn.Module):
    """Upsampling, then the skip connection's features, then a convolution block."""

    def __init__(self, in_size, out_size, up_mode, padding, batch_norm, conv_block):
        super().__init__()
        if up_mode == "upconv":
            self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2)
        elif up_mode == "upsample":
            self.up = nn.Sequential(
                nn.Upsample(mode="bilinear", scale_factor=2), nn.Conv2d(in_size, out_size, kernel_size=1))

        self.conv_block = (MSUNetConvBlock if conv_block == "msunet" else UNetConvBlock)(
            in_size, out_size, padding, batch_norm)

    def center_crop(self, layer, target_size):
        _, _, layer_height, layer_width = layer.size()
        diff_y = (layer_height - target_size[0]) // 2
        diff_x = (layer_width - target_size[1]) // 2
        return layer[:, :, diff_y: (diff_y + target_size[0]), diff_x: (diff_x + target_size[1])]

    def forward(self, x, bridge):
        up = self.up(x)
        crop1 = self.center_crop(bridge, up.shape[2:])
        concatenated = torch.cat([up, crop1], 1)
        return self.conv_block(concatenated)


def read_safetensors(path):
    """(state dict of torch tensors, metadata) from a .safetensors file.

    Opal Studio: read here rather than with the safetensors package, which is
    not one of Opal Studio's dependencies. The format is an 8-byte little-endian
    header length, a JSON header (each tensor's dtype, shape and byte range,
    plus "__metadata__"), then the raw tensor data.
    """
    import json
    import struct

    import numpy as np

    dtypes = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": None,
              "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
              "U8": np.uint8, "BOOL": np.bool_}
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
        data = fh.read()
    metadata = header.pop("__metadata__", None) or {}
    state = {}
    for name, info in header.items():
        dtype = dtypes.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"{path}: tensor {name} has unsupported dtype {info['dtype']}")
        start, stop = info["data_offsets"]
        array = np.frombuffer(data[start:stop], dtype=np.dtype(dtype).newbyteorder("<"))
        state[name] = torch.from_numpy(array.reshape(info["shape"]).copy())
    return state, metadata


def load(path, device):
    """HoverFast built from the configuration stored with its weights, in eval mode."""
    import json
    state, metadata = read_safetensors(path)
    if "config" not in metadata:
        raise ValueError(f"No 'config' metadata in {path}: not a HoverFast .safetensors model.")
    model = HoverFast(**json.loads(metadata["config"]))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
