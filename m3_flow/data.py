"""Read frozen base-camera tokens and aligned future labels without crossing episodes."""
import hashlib
import json

import h5py
import numpy as np
import torch
from torch.nn import functional as F


def file_hash(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def five_points(pose, qpos):
    w, x, y, z = F.normalize(pose[:,3:], dim=-1).unbind(-1)
    rot = torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                       2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                       2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(-1,3,3)
    width = qpos[:,-2:].sum(-1).clamp_min(0)
    local = pose.new_tensor([[0,0,0],[0,0,.05],[0,.04,0],[0,0,.08],[0,0,.08]])
    local = local.repeat(len(pose),1,1)
    local[:,3,0], local[:,4,0] = -width/2, width/2
    return local @ rot.transpose(1,2) + pose[:,None,:3]


class Frames:
    def __init__(self, trajectory, cache, horizon, heldout):
        with h5py.File(trajectory) as h, h5py.File(cache) as c:
            self.identity = json.loads(c.attrs["identity"])
            if self.identity["source_sha256"] != file_hash(trajectory):
                raise ValueError("Cache does not match the trajectory SHA-256")
            cams = json.loads(h.attrs["cameras"])
            if self.identity["cameras"] != cams or "base_camera" not in cams:
                raise ValueError("Camera identity mismatch")
            if self.identity["backbone"] != "dinov2_vits14" or self.identity["image_size"] != 224:
                raise ValueError("Expected frozen DINOv2 ViT-S/14 at 224 pixels")
            self.keys = sorted(h, key=lambda key: int(key.split("_")[-1]))
            if not 0 < heldout < len(self.keys) or set(self.keys) != set(c):
                raise ValueError("Invalid episode split or cache keys")
            self.ends = np.cumsum([len(h[k]["obs/extra/tcp_pose"])-1 for k in self.keys])
            self.split = int(self.ends[-heldout-1])
            self.patches = torch.empty(int(self.ends[-1]),256,384,dtype=torch.float16)
            now, future = [], []
            for ep, key in enumerate(self.keys):
                g, features = h[key]["obs"], c[key]["patch_feats"]
                pose = five_points(torch.tensor(g["extra/tcp_pose"][:]).float(),
                                   torch.tensor(g["agent/qpos"][:]).float())
                if features.shape != (len(pose),len(cams),256,384) or len(pose)<2:
                    raise ValueError(f"Frame/geometry mismatch in {key}")
                lo = int(self.ends[ep-1]) if ep else 0
                self.patches[lo:self.ends[ep]].copy_(torch.from_numpy(features[:-1,cams.index("base_camera")]))
                idx = torch.arange(len(pose)-1)[:,None] + torch.arange(1,horizon+1)
                now.append(pose[:-1])
                future.append(pose[idx.clamp_max(len(pose)-1)])
        self.ee, self.future = torch.cat(now), torch.cat(future)

    def fit_normalizers(self, head):
        ee = self.ee[:self.split]
        labels = (self.future[:self.split]-ee[:,None,:1]).flatten(2).reshape(-1,15)
        for name, values in (("proprio",ee.flatten(1)),("action",labels)):
            getattr(head,name+"_mean").copy_(values.mean(0))
            getattr(head,name+"_std").copy_(values.std(0,unbiased=False).clamp_min(.001))
