"""PickCube velocity field with one of three visual memories."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def sparsemax(scores):
    values = scores - scores.amax(-1, keepdim=True)
    ordered = values.sort(-1, descending=True).values
    sums = ordered.cumsum(-1)
    rank = torch.arange(1, scores.size(-1)+1, device=scores.device)
    size = (1 + ordered*rank > sums).sum(-1, keepdim=True)
    return (values - (sums.gather(-1, size-1)-1)/size).clamp_min(0)


class FlowHead(nn.Module):
    """Consumes frozen, row-major patch features and five world-frame gripper points."""
    def __init__(self, arm, feature_dim=384, patches=256, horizon=16, dim=48):
        super().__init__()
        if arm not in ("m3_sparsemax", "m3_softmax", "full_patch"):
            raise ValueError(f"Unknown arm {arm}")
        self.arm, self.horizon, self.dim = arm, horizon, dim
        self.visual = nn.Linear(feature_dim, dim)
        self.patch_pos = nn.Parameter(torch.randn(patches, dim)*.02)
        self.step_pos = nn.Parameter(torch.randn(horizon, dim)*.1)
        self.query = nn.Sequential(nn.Linear(2*15+8, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out = nn.Sequential(nn.Linear(2*dim, 2*dim), nn.SiLU(), nn.Linear(2*dim, 15))
        # All shared parameters have been initialized before the two M3 arms add queries.
        self.slots = None if arm == "full_patch" else nn.Parameter(torch.randn(8, dim))
        for name in ("proprio", "action"):
            self.register_buffer(name+"_mean", torch.zeros(15))
            self.register_buffer(name+"_std", torch.ones(15))

    def memory(self, patches):
        if patches.ndim != 3 or patches.shape[1:] != (len(self.patch_pos), self.visual.in_features):
            raise ValueError("Expected [batch, patches, frozen feature width]")
        tokens = F.layer_norm(self.visual(patches.detach().float()) + self.patch_pos, (self.dim,))
        if self.slots is None:
            return tokens, None
        scores = self.slots @ tokens.transpose(1,2) / math.sqrt(self.dim)
        a = sparsemax(scores) if self.arm == "m3_sparsemax" else scores.softmax(-1)
        # Preserve the original M3 readout: average the first and last four slots separately.
        return (a @ tokens).unflatten(1,(2,4)).mean(2), a

    def field(self, x, t, ee, memory):
        proprio = (ee.flatten(1)-self.proprio_mean)/self.proprio_std
        angles = t[:,None] * t.new_tensor([1,2,4,8]) * math.pi
        cond = torch.cat((proprio,angles.sin(),angles.cos()),-1)
        q = self.query(torch.cat((x,cond[:,None].expand(-1,self.horizon,-1)),-1)) + self.step_pos
        logits = F.layer_norm(q, (self.dim,)) @ memory.transpose(1,2) / math.sqrt(self.dim)
        readout = logits.softmax(-1)
        return self.out(torch.cat((q,readout @ memory),-1)), readout

    def target(self, ee, future):
        return ((future-ee[:,None,:1]).flatten(2)-self.action_mean)/self.action_std

    def loss(self, patches, ee, future, t, noise):
        clean = self.target(ee, future)
        mixed = torch.lerp(noise, clean, t[:,None,None])
        memory, _ = self.memory(patches)
        v, _ = self.field(mixed, t, ee, memory)
        return F.mse_loss(v, clean-noise)

    @torch.no_grad()
    def integrate(self, memory, ee, noise, steps=10):
        if steps < 1:
            raise ValueError("Euler steps must be positive")
        x = noise
        for i in range(steps):
            v, _ = self.field(x, x.new_full((len(x),), i/steps), ee, memory)
            x = x + v / steps
        return (x*self.action_std + self.action_mean).unflatten(-1,(5,3)) + ee[:,None,:1]

    @torch.no_grad()
    def sample(self, patches, ee, noise, steps=10):
        return self.integrate(self.memory(patches)[0], ee, noise, steps)
