"""What do the world model's frame latents encode? Analysis only, never used by an agent.

Two directions, both with 5-fold cross-validation split by scene (no scene is in both train and test):

  decode:  z -> quantity      How well can each quantity be read out of the latent (ridge and MLP)? As a
                              control, the same quantities are also predicted from the commanded hand pose
                              plus episode time, without the latent: the latent only adds information
                              where it beats that control.
  encode:  quantities -> z    What share of the latent's variance (and so of squared L2 distances, which is
                              what the planner scores with) do hand features vs box features explain?

Hand features are the agent's own commanded targets, replayed from its actions (not privileged).
Box features come from the simulator's privileged history in the traces (analysis only).

  .venv/bin/python analysis/probe_latents.py runs/trace-baseline-val100-s0
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE  # noqa: E402

# Task constants (cube_pick/sharpa.py, the scene XML); identical in every scene.
ACTION_SCALE = np.r_[[.015]*3, [.15]*22]
LOW = np.array([-.5, -.5, .03, -.1745, -.3491, -.5236, -.3491, 0, -.1745, -.3491, 0, 0, -.1745, -.3491, 0, 0,
                -.1745, -.3491, 0, 0, 0, -.1745, -.3491, 0, 0])
HIGH = np.array([.5, .5, .75, 1.9199, .3491, 1.3963, .3491, 1.7453, 1.5708, .3491, 1.7453, 1.3963, 1.5708, .3491,
                 1.7453, 1.3963, 1.5708, .3491, 1.7453, 1.3963, .2618, 1.5708, .3491, 1.7453, 1.3963])
# Nominal reset targets (wrist x/y vary by a few millimetres per scene).
START = np.r_[-.284, -.150, .205, [.2574, -.3491, 1.3963, .2126, 1.3959, -.1745, -.3491, .9732, 1.0601, -.1641, 0,
                                    .5529, 1.3429, -.1547, 0, .5873, .862, .2618, -.1745, .3491, .921, .6511]]
GRASP_POINT = np.array([.115, 0., -.035])          # wrist -> grasp point
GOAL_XY, GOAL_HALF = np.array([.16, 0.]), .085
# Finger-closure direction (unit mean finger-target offset before a lift, fitted offline on training-split
# scenes); used only as one of the probed hand features.
CLOSE_DIR = np.array([.38, .07, 0., .05, -.10, .18, .24, .19, .12, .17, 0., .48, -.14, .16, -.01, .39, .22, -.12,
                      .18, -.21, .14, .30])
CLOSE_DIR = CLOSE_DIR/np.linalg.norm(CLOSE_DIR)


def replay_targets(targets, actions):
    """Simulator target update for raw actions (..., T, 25) from targets (..., 25); returns (..., T, 25)."""
    out = np.empty(np.broadcast_shapes(np.shape(actions)[:-2], np.shape(targets)[:-1])+np.shape(actions)[-2:])
    cur = np.broadcast_to(targets, out.shape[:-2]+(RAW_ACTION_DIM,)).copy()
    for t in range(np.shape(actions)[-2]):
        cur = np.clip(cur+np.clip(actions[..., t, :], -1, 1)*ACTION_SCALE, LOW, HIGH)
        out[..., t, :] = cur
    return out


def episode_features(path):
    """Latents (n, 192), named scalar quantities per frame, and feature groups for the encode direction."""
    d = np.load(path)
    z = d['z'].astype(np.float32)
    n = len(z)
    steps = np.arange(n)*STRIDE
    tg = np.concatenate([START[None], replay_targets(START, d['actions'][None])[0]])[steps]  # targets at frame k
    pose = d['truth_object_pose'][steps]                                    # (n, 4, 7)
    bounds = d['truth_object_bounds'][0]
    height = bounds[:, 1, 2]-bounds[:, 0, 2]
    order = np.lexsort((pose[0, :, 0], height))                             # box order differs per episode
    pos = pose[:, order, :3]                                                # (n, 4, 3)
    rest = (height[order]/2)[None]
    grasp = tg[:, :3]+GRASP_POINT
    hand_contact = d['truth_object_hand_contacts'][steps][:, order] > 0
    table = d['truth_object_table_support'][steps][:, order]
    held = (hand_contact & ~table & (pos[..., 2] > rest+.01)).any(1)
    out_zone = np.abs(pos[..., :2]-GOAL_XY).max(-1) > GOAL_HALF
    free = out_zone & (pos[..., 2] < rest+.01)
    dist = np.where(free, np.linalg.norm(pos[..., :2]-grasp[:, None, :2], axis=-1), np.inf)
    placed = d['placed'][steps].astype(float)
    feats = {
        'hand: wrist x': tg[:, 0], 'hand: wrist y': tg[:, 1], 'hand: wrist z': tg[:, 2],
        'hand: finger closure': (tg[:, 3:]-START[3:])@CLOSE_DIR,
        'boxes: stack count (placed)': placed,
        'boxes: a box is held': held.astype(float),
        'boxes: highest box z': pos[..., 2].max(1),
        'boxes: number of free boxes': free.sum(1).astype(float),
        'boxes: nearest free box distance': np.where(free.any(1), dist.min(1), 1.),
    }
    for b in range(4):
        for a, ax in enumerate('xyz'):
            feats[f'box {b+1} ({"short" if b < 2 else "tall"}) {ax}'] = pos[:, b, a]
    groups = {'hand': tg, 'boxes': np.concatenate([pos.reshape(n, -1), held[:, None], placed[:, None]], 1),
              'time': (np.arange(n)/n)[:, None]}
    return z, feats, groups


def standardize(tr, te):
    m, s = tr.mean(0), tr.std(0)+1e-6
    return (tr-m)/s, (te-m)/s


def ridge(Xtr, Ytr, Xte, alphas=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)):
    """Ridge regression; alpha is picked on the last 15% of the training rows (scenes are contiguous)."""
    Xtr, Xte = standardize(Xtr, Xte)
    one = lambda X: np.c_[X, np.ones(len(X))]
    fit = lambda X, Y, a: np.linalg.solve(one(X).T@one(X)+a*np.eye(X.shape[1]+1), one(X).T@Y)
    cut = int(len(Xtr)*.85)
    best = min(alphas, key=lambda a: ((one(Xtr[cut:])@fit(Xtr[:cut], Ytr[:cut], a)-Ytr[cut:])**2).sum())
    return one(Xte)@fit(Xtr, Ytr, best)


def fit_mlp(Xtr, Ytr, epochs=80, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Two-layer MLP regressor with early stopping on the last 15% of the training rows; returns predict(X)."""
    xm, xs = Xtr.mean(0), Xtr.std(0)+1e-6
    ym, ys = Ytr.mean(0), Ytr.std(0)+1e-6
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    X, Y = T((Xtr-xm)/xs), T((Ytr-ym)/ys)
    cut = int(len(X)*.85)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256),
                              torch.nn.GELU(), torch.nn.Linear(256, Y.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    best, state = np.inf, None
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(cut, device=device).split(512):
            loss = ((net(X[idx])-Y[idx])**2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = ((net(X[cut:])-Y[cut:])**2).mean().item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)

    @torch.no_grad()
    def predict(Xq):
        return net(T((Xq-xm)/xs)).cpu().numpy()*ys+ym
    return predict


def mlp(Xtr, Ytr, Xte):
    return fit_mlp(Xtr, Ytr)(Xte)


def r2(y, p):
    return 1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace_dir', type=Path)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    files = sorted(glob.glob(str(args.trace_dir/'ep-*.npz')))
    eps = [episode_features(f) for f in files]
    Z = np.concatenate([e[0] for e in eps])
    names = list(eps[0][1])
    Y = np.stack([np.concatenate([e[1][k] for e in eps]) for k in names], 1)
    G = {g: np.concatenate([e[2][g] for e in eps]) for g in eps[0][2]}
    control = np.concatenate([G['hand'], G['time']], 1)
    enc_groups = {'hand': G['hand'], 'boxes': G['boxes'], 'hand + boxes': np.concatenate([G['hand'], G['boxes']], 1)}
    fold = np.concatenate([np.full(len(e[0]), i) for i, e in enumerate(eps)]) % args.folds
    print(f'{len(files)} episodes, {len(Z)} frames, {args.folds}-fold CV by scene')

    dec = {k: np.zeros_like(Y) for k in ('ridge', 'mlp', 'control')}
    enc = {g: {k: np.zeros_like(Z) for k in ('ridge', 'mlp')} for g in enc_groups}
    for f in range(args.folds):
        tr, te = fold != f, fold == f
        dec['ridge'][te] = ridge(Z[tr], Y[tr], Z[te])
        dec['mlp'][te] = mlp(Z[tr], Y[tr], Z[te])
        dec['control'][te] = mlp(control[tr], Y[tr], control[te])
        for g, X in enc_groups.items():
            enc[g]['ridge'][te] = ridge(X[tr], Z[tr], X[te])
            enc[g]['mlp'][te] = mlp(X[tr], Z[tr], X[te])
        print(f'  fold {f+1}/{args.folds} done', flush=True)

    decode = {k: dict(zip(names, map(float, r2(Y, p)))) for k, p in dec.items()}
    sst = ((Z-Z.mean(0))**2).sum()
    share = {g: {k: float(1-((Z-p)**2).sum()/sst) for k, p in v.items()} for g, v in enc.items()}

    print('\nDECODE  z -> quantity   (held-out R^2; 1 = perfectly readable, 0 = no better than the mean)')
    print(f'  {"quantity":38s} {"ridge":>7s} {"mlp":>7s} {"hand+time (no z)":>17s}')
    for k in names:
        print(f'  {k:38s} {decode["ridge"][k]:7.2f} {decode["mlp"][k]:7.2f} {decode["control"][k]:17.2f}')
    print('\nENCODE  quantities -> z   (share of latent variance explained, held-out)')
    print(f'  {"features":38s} {"ridge":>7s} {"mlp":>7s}')
    for g, v in share.items():
        print(f'  {g:38s} {v["ridge"]:7.2f} {v["mlp"]:7.2f}')
    out = args.out or args.trace_dir/'analysis'/'probe_latents.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(episodes=len(files), frames=len(Z), folds=args.folds, decode=decode,
                                   encode_share=share), indent=1))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
