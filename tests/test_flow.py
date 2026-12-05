import json

import h5py
import numpy as np
import pytest
import torch

from m3_flow.data import Frames, file_hash, five_points
from m3_flow.model import FlowHead
from m3_flow.train import ARMS, paired_batches


def head(arm):
    torch.manual_seed(153)
    return FlowHead(arm, feature_dim=24, patches=256, horizon=16, dim=24)


def test_shared_initialization_and_paired_batches():
    models = [head(a) for a in ARMS]
    common = dict(models[-1].named_parameters())
    for name,w in common.items():
        assert all(torch.equal(w,dict(m.named_parameters())[name]) for m in models)
    assert torch.equal(models[0].slots,models[1].slots)
    assert models[-1].slots is None
    a, b = [list(paired_batches(11,4,3,16,165)) for _ in range(2)]
    assert all(torch.equal(x,y) for u,v in zip(a,b) for x,y in zip(u,v))


@pytest.mark.parametrize("arm",ARMS)
def test_visual_route_and_action_gradients(arm):
    net = head(arm)
    patches = torch.randn(2,256,24,requires_grad=True)
    ee = torch.randn(2,5,3)
    noise = torch.randn(2,16,15)
    t = torch.tensor([.2,.6])
    mem, slots = net.memory(patches)
    _, a = net.field(noise,t,ee,mem)
    probs = a if slots is None else slots
    assert torch.allclose(probs.sum(-1), torch.ones_like(probs[...,0]), atol=1e-5)
    if arm == "full_patch":
        assert slots is None and a.shape==(2,16,256) and (a>0).all()
    else:
        assert slots.shape==(2,8,256) and a.shape==(2,16,2)
        assert (slots==0).any() if arm=="m3_sparsemax" else (slots>0).all()
    net.loss(patches,ee,torch.randn(2,16,5,3),t,noise).backward()
    assert patches.grad is None
    for p in net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    pred = net.sample(patches,ee,noise,3)
    assert pred.shape==(2,16,5,3) and pred.isfinite().all()


def test_episode_boundaries_normalization_and_cache_identity(tmp_path):
    trajectory,cache = tmp_path/"train.h5",tmp_path/"features.h5"
    with h5py.File(trajectory,"w") as h:
        h.attrs["cameras"] = json.dumps(["base_camera"])
        for ep in range(3):
            g=h.create_group(f"traj_{ep}/obs")
            pose=np.zeros((4,7),dtype="f4")
            pose[:,3]=1
            pose[:,0]=ep*100+np.arange(4)
            g["extra/tcp_pose"]=pose
            g["agent/qpos"]=np.zeros((4,9),dtype="f4")
    with h5py.File(cache,"w") as c:
        c.attrs["identity"]=json.dumps(dict(source_sha256=file_hash(trajectory), image_size=224,
                                            cameras=["base_camera"],backbone="dinov2_vits14"))
        for ep in range(3):
            c.create_dataset(f"traj_{ep}/patch_feats",shape=(4,1,256,384),dtype="f2")
    ds = Frames(trajectory,cache,16,1)
    assert ds.split==6 and ds.ee.shape[0]==9
    assert torch.equal(ds.future[2,:,0,0], torch.full((16,),3.))
    model=head("full_patch")
    ds.fit_normalizers(model)
    expected=model.action_mean.clone()
    ds.future[ds.split:]+=500
    ds.fit_normalizers(model)
    assert torch.equal(expected,model.action_mean) and model.proprio_mean[0]==51
    with h5py.File(trajectory,"a") as h:
        h.attrs["changed"]=True
    with pytest.raises(ValueError,match="SHA-256"):
        Frames(trajectory,cache,16,1)


def test_keypoints_keep_fingertip_width_under_rotation():
    pose = torch.tensor([[.1,.2,.3,.5,.5,.5,.5]])
    qpos = torch.zeros(1,9)
    qpos[:,-2:] = .02
    kpts=five_points(pose,qpos)
    assert torch.allclose(kpts[0,0],pose[0,:3])
    assert torch.allclose(kpts[0,1]-kpts[0,0],torch.tensor([.05,0.,0.]))
    assert torch.allclose((kpts[:,3]-kpts[:,4]).norm(dim=-1),torch.tensor([.04]))
