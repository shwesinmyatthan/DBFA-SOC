"""FlowGate uncertainty-aware expert router."""
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 15


class FlowGate(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32).clone())
        self.net = nn.Sequential(nn.Linear(4 * K + 8, 64), nn.SiLU(), nn.Dropout(0.25),
                                 nn.Linear(64, 4 * K))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, weights=False):
        entropy = -(x.exp() * x).sum(-1)
        top = x.topk(2, dim=-1).values
        margin = top[..., 0] - top[..., 1]
        residual = 1.5 * self.net(torch.cat((x.flatten(1), entropy, margin), dim=1)).reshape(-1, 4, K).tanh()
        logits_w = self.alpha[None, :, None] + residual
        if weights:
            return logits_w.softmax(dim=1)
        log_mix = F.log_softmax(logits_w, dim=1)
        return F.log_softmax(torch.logsumexp(log_mix + x, dim=1), dim=-1)
