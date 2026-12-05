"""Paired, offline PickCube comparison on one base-camera DINOv2 cache."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Frames
from .model import FlowHead

ARMS = ("m3_sparsemax", "m3_softmax", "full_patch")


def paired_batches(split, batch, steps, horizon, seed):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        yield (torch.randint(split, (batch,), generator=gen),
               torch.rand(batch, generator=gen),
               torch.randn(batch, horizon, 15, generator=gen))


@torch.no_grad()
def evaluate(model, ds, args):
    model.eval()
    gen = torch.Generator().manual_seed(args.seed+2)
    device = model.patch_pos.device
    errors, repeat, positive, effective = [], [], [], []
    for lo in range(ds.split, len(ds.ee), args.batch_size):
        sl = slice(lo, lo+args.batch_size)
        ee = ds.ee[sl].to(device)
        future = ds.future[sl].to(device)
        noise = torch.randn(len(ee), model.horizon, 15, generator=gen).to(device)
        mem, slot_weights = model.memory(ds.patches[sl].to(device))
        pred = model.integrate(mem, ee, noise, args.euler_steps)
        # Inspect the readout at the first inference step, using the same initial noise.
        if slot_weights is None:
            _, patch_weights = model.field(noise, ee.new_zeros(len(ee)), ee, mem)
        else:
            patch_weights = slot_weights
        positive.append((patch_weights>0).sum(-1).float().mean(-1).cpu())
        effective.append(patch_weights.square().sum(-1).reciprocal().mean(-1).cpu())
        errors.append((100*(pred-future).norm(dim=-1)).mean(-1).cpu())
        repeat.append((100*(ee[:,None]-future).norm(dim=-1)).mean(-1).cpu())
    err, stay = torch.cat(errors), torch.cat(repeat)
    def metrics(x):
        return dict(cm_first4=x[:,:4].mean().item(), cm_all16=x.mean().item())
    rows = []
    start = 0
    for k, end in zip(ds.keys[-args.heldout:], ds.ends[-args.heldout:], strict=True):
        stop = int(end-ds.split)
        rows.append(dict(episode=k, frames=stop-start, **metrics(err[start:stop])))
        start = stop
    return dict(**metrics(err), repeat_pose=metrics(stay), episodes=rows,
                sources_per_action_query=mem.size(1), positive_patches=torch.cat(positive).mean().item(),
                effective_patches=torch.cat(effective).mean().item(),
                patch_weight_rows="action steps at t=0" if model.slots is None else "M3 slots")


def train_arm(arm, ds, args):
    # Initialize common layers on CPU in the same order, independent of arm and device.
    torch.manual_seed(args.seed)
    kwargs = dict(arm=arm, horizon=16, dim=48)
    head = FlowHead(**kwargs)
    ds.fit_normalizers(head)
    head.to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.0001)
    losses = []
    batches = paired_batches(ds.split, args.batch_size, args.steps, head.horizon, args.seed+1)
    for step, (ids,t,noise) in enumerate(batches,1):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss = head.loss(ds.patches[ids].to(args.device), ds.ee[ids].to(args.device),
                         ds.future[ids].to(args.device), t.to(args.device), noise.to(args.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step in (1,args.steps) or step % 200 == 0:
            print(f"{arm} step {step}/{args.steps} velocity MSE {loss.item():.4f}", flush=True)
    val = evaluate(head, ds, args)
    checkpoint = args.output/f"{arm}.pt"
    temp = checkpoint.with_suffix(".tmp")
    torch.save(dict(model_config=kwargs, state_dict=head.cpu().state_dict(), steps=args.steps,
                    seed=args.seed, cache_identity=ds.identity), temp)
    temp.replace(checkpoint)
    print(f"{arm} held-out error {val['cm_all16']:.3f} cm", flush=True)
    return dict(parameters=sum(p.numel() for p in head.parameters()), loss_curve=losses, validation=val)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--steps", type=int, default=8, help="Optimizer updates per arm")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--heldout", type=int, default=8)
    p.add_argument("--euler-steps", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=153)
    p.add_argument("--device", default="cpu", choices=("cpu","cuda","mps"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if min(args.steps,args.batch_size,args.euler_steps,args.threads)<1 or not np.isfinite(args.lr) or args.lr<=0:
        p.error("Steps, batch size, threads and learning rate must be positive")
    if args.output.exists():
        p.error("Choose a new output directory to keep previous results")
    torch.set_num_threads(args.threads)
    ds = Frames(args.trajectory, args.cache, 16, args.heldout)
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Loaded {ds.split} train and {len(ds.ee)-ds.split} held-out transitions", flush=True)
    result = dict(seed=args.seed, batch_size=args.batch_size, steps_per_arm=args.steps, lr=args.lr,
                  device=args.device, torch_version=str(torch.__version__), euler_steps=args.euler_steps,
                  train_episodes=len(ds.keys)-args.heldout, validation_episodes=args.heldout,
                  train_transitions=ds.split, validation_transitions=len(ds.ee)-ds.split,
                  cache_identity=ds.identity, arms={})
    for arm in ARMS:
        result["arms"][arm] = train_arm(arm, ds, args)
        path = args.output/"metrics.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()
