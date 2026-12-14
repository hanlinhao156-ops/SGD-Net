import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
from open_clip.tokenizer import SimpleTokenizer
from open_clip.transformer import QuickGELU, TextTransformer
from timm.models.vision_transformer import Block
from torch import nn

URL = (
    "https://huggingface.co/datasets/SFXX/ulip/resolve/main/ULIP-2/pretrained_models/"
    "ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt"
)
SHA256 = "cfc38991c6727a3eac0f96ee06982247d1e755a863fea8d293c1c6c9387cb95a"


def fetch_weights(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path if path.exists() else path.with_suffix(".pt.part")
    if not path.exists():
        print(f"Downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"SHA-256 mismatch: {target}")
    if target != path:
        target.replace(path)
    print(f"{path}  {digest}")


def load_weights(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found. Run python -m sgdnet download")
    types = [
        argparse.Namespace,
        np.dtype,
        np.dtypes.Float64DType,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]
    with torch.serialization.safe_globals(types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("state_dict", checkpoint)
    return {k.removeprefix("module."): v for k, v in state.items()}


class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first_conv = self.conv(3, 128)
        self.second_conv = self.conv(512, 512)

    @staticmethod
    def conv(channels, hidden):
        return nn.Sequential(
            nn.Conv1d(channels, hidden, 1), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Conv1d(hidden, 256, 1)
        )

    def forward(self, patches):
        b, m, k, _ = patches.shape
        local = self.first_conv(patches.reshape(b * m, k, 3).transpose(1, 2))
        pooled = local.amax(2, keepdim=True).expand_as(local)
        tokens = self.second_conv(torch.cat([pooled, local], dim=1))
        return tokens.amax(2).reshape(b, m, -1)


class PointBERT(nn.Module):
    layers = (3, 6, 9, 12)

    def __init__(self):
        super().__init__()
        self.encoder = PatchEncoder()
        self.reduce_dim = nn.Linear(256, 384)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, 384))
        self.blocks = nn.ModuleList(
            Block(384, 6, qkv_bias=False, norm_layer=nn.LayerNorm) for _ in range(12)
        )
        self.norm = nn.LayerNorm(384)

    def forward(self, patches, centers, projection):
        x = self.reduce_dim(self.encoder(patches))
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1)
        position = torch.cat([self.cls_pos.expand(len(x), -1, -1), self.pos_embed(centers)], 1)
        features = []
        for number, block in enumerate(self.blocks, 1):
            x = block(x + position)
            if number in self.layers:
                z = self.norm(x)
                cls = z[:, :1].expand_as(z[:, 1:])
                features.append(torch.cat((cls, z[:, 1:]), -1) @ projection)
        return features, z[:, 0]


class ULIP(nn.Module):
    def __init__(self, path):
        super().__init__()
        state = load_weights(path)
        point = {
            k.removeprefix("point_encoder.").replace("blocks.blocks.", "blocks."): v
            for k, v in state.items()
            if k.startswith("point_encoder.")
        }
        self.point = PointBERT()
        self.point.load_state_dict(point, strict=True)
        self.register_buffer("projection", state["pc_projection"].float())
        self.text = TextTransformer(act_layer=QuickGELU)
        self.text.load_state_dict({k: state[k] for k in self.text.state_dict()}, strict=True)
        self.requires_grad_(False)
        self.eval()

    @staticmethod
    def tokenize(names, context):
        templates = ("a normal point cloud of a {}", "an anomalous point cloud of a {}")
        texts = [pattern.format(name.replace("_", " ")) for name in names for pattern in templates]
        ids = SimpleTokenizer()(texts)
        length = int(ids.argmax(dim=-1).max()) + 1
        if length + context > ids.size(1):
            raise ValueError("Text and prompts exceed the CLIP context window")
        return ids[:, :length].reshape(len(names), 2, -1)

    def anchors(self, ids, context):
        text = self.text
        ids = ids.flatten(0, 1)
        ctx = context.flatten(0, 1)
        words = text.token_embedding(ids)
        tokens = torch.cat([words[:, :1], ctx, words[:, 1:]], dim=1)
        length = tokens.size(1)
        x = tokens + text.positional_embedding[:length]
        x = text.transformer(x, attn_mask=text.attn_mask[:length, :length])
        eos = ids.argmax(dim=-1) + ctx.size(1)
        x = text.ln_final(x[torch.arange(len(ids), device=x.device), eos])
        return (x @ text.text_projection).view(-1, 2, 512)

    @torch.no_grad()
    def forward(self, batch):
        return self.point(batch["patches"], batch["centers"], self.projection)
