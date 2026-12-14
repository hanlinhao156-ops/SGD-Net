import torch
import torch.nn.functional as F
from torch import nn

from .spatial import upsample
from .ulip import ULIP


class SemanticTeacher(nn.Module):
    def __init__(self, cfg, names):
        super().__init__()
        self.ulip = ULIP(cfg.weights)
        self.head, self.prompt = cfg.head, cfg.prompt
        n_ctx = 0 if cfg.head == "frozen" else cfg.context
        self.context = nn.Parameter(torch.randn(len(names), 2, n_ctx, 512) * 0.02)
        self.category = nn.Parameter(torch.randn(len(names), 128) * 0.02)
        self.instance = nn.Linear(384, 128)
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Linear(128, 512))
            for _ in self.ulip.point.layers
        )
        if cfg.head == "binary":
            self.classifier = nn.Linear(512, 1)
            self.context.requires_grad_(False)
        if cfg.head == "shuffled":
            if len(names) < 2:
                raise ValueError("Shuffled anchors need at least two classes")
            names_for_text = names[1:] + names[:1]
        else:
            names_for_text = names
        if cfg.head == "frozen":
            self.requires_grad_(False)
        self.register_buffer("ids", self.ulip.tokenize(names_for_text, n_ctx), persistent=False)
        self.register_buffer(
            "seen", torch.tensor([n not in cfg.holdout for n in names]), persistent=False
        )
        self.register_buffer("cached_text", None, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.ulip.eval()
        self.cached_text = None
        return self

    def adapted_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("ulip.")}

    def load_adapted(self, state):
        if state.keys() != self.adapted_state().keys():
            raise ValueError("Teacher checkpoint is incompatible with this model")
        self.load_state_dict(state, strict=False)
        self.cached_text = None

    def class_values(self, values):
        if self.training:
            return values
        mask = self.seen.reshape(-1, *([1] * (values.ndim - 1)))
        return torch.where(mask, values, values[self.seen].mean(0, keepdim=True))

    def text_features(self, cls):
        if not self.training and not torch.is_grad_enabled():
            if self.cached_text is None:
                self.cached_text = self.ulip.anchors(self.ids, self.class_values(self.context))
            return self.cached_text[cls]
        unique, inverse = torch.unique(cls, return_inverse=True)
        text = self.ulip.anchors(self.ids[unique], self.class_values(self.context)[unique])
        return text[inverse]

    def forward(self, batch, *, scores=True, features=True):
        layers, token = self.ulip(batch)
        cls = batch["cls"]
        if self.head != "frozen":
            cat = self.class_values(self.category)[cls]
            inst = self.instance(token)
            if self.prompt not in ("both", "category"):
                cat = torch.zeros_like(cat)
            if self.prompt not in ("both", "instance"):
                inst = torch.zeros_like(inst)
            prompts = torch.cat([cat, inst], -1)[:, None].expand(-1, layers[0].size(1), -1)
            layers = [x + adapt(torch.cat([prompts, x], -1)) for x, adapt in zip(layers, self.adapters)]
        tokens = torch.stack(layers, dim=1)
        idx, w = batch["t_idx"], batch["t_w"]
        dense = upsample(tokens.mean(1), idx, w) if features else None
        sem = None
        if scores:
            if self.head == "binary":
                prob = self.classifier(tokens).sigmoid().squeeze(-1)
            else:
                anchors = F.normalize(self.text_features(cls).float(), dim=-1)
                logits = torch.einsum("blmd,bcd->blmc", F.normalize(tokens.float(), dim=-1), anchors)
                prob = logits.float().softmax(-1)[..., 1]
            sem = upsample(prob.mean(1, keepdim=False).unsqueeze(-1), idx, w).squeeze(-1)
        return sem, dense


def segmentation_loss(prob, target, cfg):
    p = prob.float().clamp(1e-6, 1 - 1e-6)
    pt = torch.where(target > 0, p, 1 - p)
    alpha = torch.where(target > 0, 0.25, 0.75)
    focal = -(alpha * (1 - pt).square() * pt.log()).mean(-1)
    dice = 1 - (2 * (p * target).sum(-1) + 1) / (p.sum(-1) + target.sum(-1) + 1)
    return (cfg.focal * focal + cfg.dice * dice).mean()
