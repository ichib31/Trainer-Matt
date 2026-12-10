"""Behaviour cloning: teach the policy to copy the human moves `converter.convert` extracted.

    python train_il.py il_dataset.npz --out policy_il.pt --epochs 10

Each row of the dataset is one decision: the encoded state, which of the 6 choices the player
made (hand slot 0-3, wait, hero ability) and, for a card, the own-view tile it was placed on.
The `which` head is trained with cross-entropy over the choices that were open at the time; the
`where` head with cross-entropy over tiles, on card rows only.
"""
from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model import Policy, load_policy, save_policy
from sim import HAND_SIZE, N_CHOICES, NOOP

Batch = dict[str, torch.Tensor]

# dataset key -> dtype the policy (or the loss) wants
DTYPES: dict[str, torch.dtype] = {
    'glob': torch.float32, 'units': torch.float32, 'unit_ids': torch.int64, 'hand_ids': torch.int64,
    'next_id': torch.int64, 'card_mask': torch.bool, 'slot': torch.int64, 'tile': torch.int64,
    'game': torch.int64,
}


def load_dataset(path: str) -> Batch:
    """Read a converter .npz into tensors of the dtypes in `DTYPES`."""
    with np.load(path) as f:
        missing = set(DTYPES) - set(f.files)
        if missing:
            raise KeyError(f"{path} is missing arrays {sorted(missing)}")
        return {k: torch.from_numpy(np.asarray(f[k])).to(dt) for k, dt in DTYPES.items()}


def n_rows(data: Batch) -> int:
    return int(data['slot'].shape[0])


def subset(data: Batch, idx: torch.Tensor) -> Batch:
    """Rows `idx` (index or boolean mask) of every array."""
    return {k: v[idx] for k, v in data.items()}


def split_by_game(data: Batch, val_frac: float, seed: int = 0) -> tuple[Batch, Batch]:
    """(train, validation), split by whole games so no game is in both.

    With at least two games and val_frac > 0 each side gets at least one game.
    """
    games = np.unique(data['game'].numpy())
    n_val = int(round(len(games) * val_frac))
    if val_frac > 0 and len(games) > 1:
        n_val = min(max(n_val, 1), len(games) - 1)
    val_games = np.random.default_rng(seed).permutation(games)[:n_val]
    is_val = torch.from_numpy(np.isin(data['game'].numpy(), val_games))
    return subset(data, ~is_val), subset(data, is_val)


def policy_outputs(policy: Policy, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    return policy(batch['glob'], batch['units'], batch['unit_ids'], batch['hand_ids'], batch['next_id'])


def bc_loss(policy: Policy, batch: Batch, wait_weight: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Behaviour-cloning loss (which + where cross-entropy) and metrics for one batch.

    Illegal choices (card_mask False) are excluded from the which softmax, except the labelled
    choice, which is always kept so the loss stays finite. `tile` is only read on card rows.
    Metrics: loss, which_loss, tile_loss, which_acc, card_acc (which-accuracy on card rows),
    tile_acc, and the row counts rows / card_rows the accuracies are over (accuracies are NaN
    when their count is 0).
    """
    which, where = policy_outputs(policy, batch)
    slot = batch['slot']
    rows = torch.arange(slot.shape[0], device=slot.device)

    legal = batch['card_mask'].clone()
    legal[rows, slot] = True
    logits = which.masked_fill(~legal, -float('inf'))
    weight = torch.ones(N_CHOICES, device=which.device)
    weight[NOOP] = wait_weight
    which_loss = F.cross_entropy(logits, slot, weight=weight)

    card = (slot < HAND_SIZE) & (batch['tile'] >= 0)
    card_idx = rows[card]
    if card_idx.numel():
        tile_logits = where[card_idx, slot[card_idx]]
        tile_target = batch['tile'][card_idx]
        tile_loss = F.cross_entropy(tile_logits, tile_target)
        tile_acc = (tile_logits.argmax(-1) == tile_target).float().mean().item()
    else:
        tile_loss = where.sum() * 0.0  # keeps the graph connected
        tile_acc = math.nan

    with torch.no_grad():
        hit = logits.argmax(-1) == slot
        n_card = int(card_idx.numel())
        metrics = {
            'which_loss': which_loss.item(), 'tile_loss': tile_loss.item(),
            'which_acc': hit.float().mean().item() if slot.numel() else math.nan,
            'card_acc': hit[card_idx].float().mean().item() if n_card else math.nan,
            'tile_acc': tile_acc, 'rows': float(slot.numel()), 'card_rows': float(n_card),
        }
    loss = which_loss + tile_loss
    metrics['loss'] = loss.item()
    return loss, metrics


class Meter:
    """Row-weighted averages of bc_loss metrics over many batches."""

    PER_ROW = ('loss', 'which_loss', 'which_acc')
    PER_CARD = ('tile_loss', 'tile_acc', 'card_acc')

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.rows = 0.0
        self.card_rows = 0.0

    def add(self, m: dict[str, float]) -> None:
        for k in self.PER_ROW:
            self.sums[k] = self.sums.get(k, 0.0) + m[k] * m['rows']
        if m['card_rows']:
            for k in self.PER_CARD:
                self.sums[k] = self.sums.get(k, 0.0) + m[k] * m['card_rows']
        self.rows += m['rows']
        self.card_rows += m['card_rows']

    def result(self) -> dict[str, float]:
        out = {k: self.sums.get(k, 0.0) / self.rows if self.rows else math.nan for k in self.PER_ROW}
        out.update({k: self.sums.get(k, 0.0) / self.card_rows if self.card_rows else math.nan
                    for k in self.PER_CARD})
        out['rows'] = self.rows
        out['card_rows'] = self.card_rows
        return out


def to_device(batch: Batch, device: str | torch.device) -> Batch:
    return {k: v.to(device) for k, v in batch.items()}


def evaluate_bc(policy: Policy, data: Batch, batch_size: int, wait_weight: float,
                device: str | torch.device = 'cpu') -> dict[str, float]:
    """bc_loss metrics over a whole dataset, without training."""
    meter = Meter()
    policy.eval()
    with torch.no_grad():
        for start in range(0, n_rows(data), batch_size):
            idx = torch.arange(start, min(start + batch_size, n_rows(data)))
            meter.add(bc_loss(policy, to_device(subset(data, idx), device), wait_weight)[1])
    return meter.result()


def _fmt(m: dict[str, float]) -> str:
    return (f"loss {m['loss']:.4f} (which {m['which_loss']:.4f}, tile {m['tile_loss']:.4f}) "
            f"acc {m['which_acc']:.3f} card {m['card_acc']:.3f} tile {m['tile_acc']:.3f}")


def train(data_path: str, out: str = 'policy_il.pt', epochs: int = 10, batch_size: int = 256,
          lr: float = 1e-3, val_frac: float = 0.1, wait_weight: float = 1.0, seed: int = 0,
          device: str = 'cpu', init: str | None = None, weight_decay: float = 0.0) -> dict[str, Any]:
    """Behaviour-clone a policy from `data_path`, save it to `out`; returns the last epoch's metrics.

    The result has keys 'train' and 'val' (dicts of bc_loss metrics; 'val' is empty when there is
    no validation split) plus 'epochs', 'train_rows' and 'val_rows'.
    """
    torch.manual_seed(seed)
    data = load_dataset(data_path)
    train_set, val_set = split_by_game(data, val_frac, seed)
    print(f"{n_rows(data)} rows from {len(torch.unique(data['game']))} games: "
          f"{n_rows(train_set)} train, {n_rows(val_set)} validation")
    if n_rows(train_set) == 0:
        raise ValueError("no training rows")

    policy = load_policy(init).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    result: dict[str, Any] = {'epochs': epochs, 'train_rows': n_rows(train_set),
                              'val_rows': n_rows(val_set), 'train': {}, 'val': {}}
    for epoch in range(1, epochs + 1):
        policy.train()
        meter = Meter()
        order = torch.randperm(n_rows(train_set), generator=gen)
        for start in range(0, len(order), batch_size):
            batch = to_device(subset(train_set, order[start:start + batch_size]), device)
            loss, m = bc_loss(policy, batch, wait_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            meter.add(m)
        result['train'] = meter.result()
        line = f"epoch {epoch}/{epochs}  train {_fmt(result['train'])}"
        if n_rows(val_set):
            result['val'] = evaluate_bc(policy, val_set, batch_size, wait_weight, device)
            line += f"  |  val {_fmt(result['val'])}"
        print(line, flush=True)
        save_policy(policy, out)
    if epochs < 1:
        save_policy(policy, out)
    print(f"saved {out}")
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', help='.npz written by converter.py')
    p.add_argument('--out', default='policy_il.pt', help='checkpoint to write (default: policy_il.pt)')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.0)
    p.add_argument('--val-frac', type=float, default=0.1, help='share of games held out for validation')
    p.add_argument('--wait-weight', type=float, default=1.0,
                   help='class weight of the "wait" label (wait rows outnumber card rows ~4:1)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu', help='cpu, cuda or mps')
    p.add_argument('--init', default=None, help='checkpoint to start from (default: fresh policy)')
    a = p.parse_args(argv)
    train(a.data, a.out, a.epochs, a.batch_size, a.lr, a.val_frac, a.wait_weight, a.seed, a.device,
          a.init, a.weight_decay)


if __name__ == '__main__':
    main()
