"""REINFORCE fine-tuning of the policy in RoyaleEnv.

    python train_rl.py --init policy_il.pt --out policy_rl.pt --opponent random --episodes 2000

Each step the policy picks one of the 6 choices among those legal right now and, for a hand slot,
a tile among the slot's legal tiles; the step's log-probability is the sum of the two. Returns are
discounted reward-to-go, normalised across each batch of episodes, plus an entropy bonus.
For `--opponent self` the opponent is a frozen copy of the policy, refreshed every
`--refresh-every` updates.
"""
from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from agent import masked, obs_to_tensors
from env import Info, NoopOpponent, Opponent, PolicyOpponent, RandomOpponent, RoyaleEnv
from model import Policy, load_policy, save_policy
from sim import HAND_SIZE

OPPONENTS = ('random', 'noop', 'self')


@dataclass
class Episode:
    log_probs: torch.Tensor          # [steps], carries grad unless run under torch.no_grad()
    entropies: torch.Tensor          # [steps], same
    rewards: list[float] = field(default_factory=list)
    total: float = 0.0
    info: Info = field(default_factory=dict)  # env info after the last step

    @property
    def steps(self) -> int:
        return len(self.rewards)


def _pick(dist: torch.distributions.Categorical, greedy: bool) -> torch.Tensor:
    return dist.probs.argmax() if greedy else dist.sample()


def run_episode(env: RoyaleEnv, policy: Policy, seed: int | None = None, greedy: bool = False) -> Episode:
    """Play one game with `policy` controlling env.team; returns per-step log-probs and rewards."""
    obs, info = env.reset(seed=seed)
    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        card_mask, tile_masks = env.action_masks()
        which, where = policy(*obs_to_tensors(obs))
        d_slot = torch.distributions.Categorical(logits=masked(which[0], card_mask))
        slot_t = _pick(d_slot, greedy)
        slot = int(slot_t.item())
        lp, ent = d_slot.log_prob(slot_t), d_slot.entropy()
        tile = 0
        if slot < HAND_SIZE:
            d_tile = torch.distributions.Categorical(logits=masked(where[0, slot], tile_masks[slot]))
            tile_t = _pick(d_tile, greedy)
            tile = int(tile_t.item())
            lp = lp + d_tile.log_prob(tile_t)
            ent = ent + d_tile.entropy()
        obs, reward, terminated, truncated, info = env.step((slot, tile))
        log_probs.append(lp)
        entropies.append(ent)
        rewards.append(reward)
        done = terminated or truncated
    return Episode(torch.stack(log_probs), torch.stack(entropies), rewards, sum(rewards), info)


def returns(rewards: list[float], gamma: float) -> torch.Tensor:
    """Discounted reward-to-go: out[t] = sum_k gamma**k * rewards[t + k]."""
    out = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        out[t] = acc
    return torch.from_numpy(out).float()


def update(optimizer: torch.optim.Optimizer, episodes: list[Episode], gamma: float,
           entropy_coef: float = 0.0, max_grad_norm: float | None = 1.0) -> float:
    """One REINFORCE step on a batch of episodes; returns the loss.

    Returns are normalised (zero mean, unit std) across every step of the batch.
    """
    rets = torch.cat([returns(ep.rewards, gamma) for ep in episodes])
    log_probs = torch.cat([ep.log_probs for ep in episodes])
    entropies = torch.cat([ep.entropies for ep in episodes])
    adv = rets - rets.mean()
    if adv.numel() > 1:
        adv = adv / (rets.std() + 1e-8)
    loss = -(log_probs * adv).mean() - entropy_coef * entropies.mean()
    optimizer.zero_grad()
    loss.backward()
    if max_grad_norm is not None:
        params = [p for g in optimizer.param_groups for p in g['params']]
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    return float(loss.item())


def make_opponent(kind: str, seed: int = 0, policy: Policy | None = None, p_play: float = 0.5,
                  greedy: bool = False) -> Opponent:
    """'random', 'noop', 'self' (a frozen copy of `policy`) or a path to a policy checkpoint."""
    if kind == 'random':
        return RandomOpponent(p_play=p_play, seed=seed)
    if kind == 'noop':
        return NoopOpponent()
    if kind == 'self':
        if policy is None:
            raise ValueError("opponent 'self' needs a policy")
        frozen = copy.deepcopy(policy).eval()
        frozen.requires_grad_(False)
        return PolicyOpponent(frozen, greedy=greedy)
    if kind.endswith('.pt'):
        opp = load_policy(kind).eval()
        opp.requires_grad_(False)
        return PolicyOpponent(opp, greedy=greedy)
    raise ValueError(f"unknown opponent {kind!r}: use one of {OPPONENTS} or a .pt checkpoint")


def won(info: Info, team: int) -> bool:
    return bool(info.get('winner') == team)


def train(episodes: int = 1000, batch: int = 8, opponent: str = 'random', init: str | None = None,
          out: str = 'policy_rl.pt', lr: float = 1e-4, gamma: float = 0.99, entropy_coef: float = 0.01,
          seed: int = 0, refresh_every: int = 10, decision_ticks: int = 10, max_ticks: int | None = None,
          team: int = 0, shuffle: int = 1, p_play: float = 0.5, save_every: int = 10,
          max_grad_norm: float | None = 1.0) -> dict[str, Any]:
    """Train with REINFORCE for `episodes` games, `batch` games per update; saves to `out`.

    Returns {'updates', 'episodes', 'mean_reward', 'win_rate' (last batch), 'history'
    (per-update dicts with mean_reward, win_rate, loss, steps)}.
    """
    torch.manual_seed(seed)
    seeds = np.random.default_rng(seed)
    policy = load_policy(init)
    policy.train()
    opp = make_opponent(opponent, seed, policy, p_play)
    env = RoyaleEnv(opponent=opp, team=team, decision_ticks=decision_ticks, max_ticks=max_ticks,
                    shuffle=shuffle)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    n_updates = max(1, math.ceil(episodes / batch))
    history: list[dict[str, float]] = []
    played = 0
    for u in range(1, n_updates + 1):
        n = min(batch, episodes - played) if episodes > played else batch
        eps = [run_episode(env, policy, seed=int(seeds.integers(2**31))) for _ in range(n)]
        played += n
        loss = update(optimizer, eps, gamma, entropy_coef, max_grad_norm)
        stats = {
            'update': float(u), 'episodes': float(played), 'loss': loss,
            'mean_reward': float(np.mean([e.total for e in eps])),
            'win_rate': float(np.mean([won(e.info, team) for e in eps])),
            'steps': float(np.mean([e.steps for e in eps])),
        }
        history.append(stats)
        print(f"update {u}/{n_updates}  episodes {played}  reward {stats['mean_reward']:+.3f}  "
              f"win {stats['win_rate']:.2f}  loss {loss:+.4f}  steps {stats['steps']:.0f}", flush=True)
        if opponent == 'self' and u % refresh_every == 0 and isinstance(opp, PolicyOpponent):
            opp.policy.load_state_dict(policy.state_dict())
        if save_every and u % save_every == 0:
            save_policy(policy, out)
    save_policy(policy, out)
    print(f"saved {out}")
    last = history[-1]
    return {'updates': n_updates, 'episodes': played, 'mean_reward': last['mean_reward'],
            'win_rate': last['win_rate'], 'history': history}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--episodes', type=int, default=1000, help='games to play in total')
    p.add_argument('--batch', type=int, default=8, help='games per policy update')
    p.add_argument('--opponent', default='random',
                   help="'random', 'noop', 'self' or a policy checkpoint (.pt)")
    p.add_argument('--init', default=None, help='checkpoint to start from, e.g. policy_il.pt')
    p.add_argument('--out', default='policy_rl.pt')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--max-grad-norm', type=float, default=1.0, help='0 disables clipping')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--refresh-every', type=int, default=10, help="self-play: updates between opponent refreshes")
    p.add_argument('--decision-ticks', type=int, default=10, help='simulator ticks per decision (20 = 1 s)')
    p.add_argument('--max-ticks', type=int, default=None, help='cut games short at this tick')
    p.add_argument('--team', type=int, default=0, choices=(0, 1))
    p.add_argument('--shuffle', type=int, default=1, choices=(0, 1, 2))
    p.add_argument('--p-play', type=float, default=0.5, help='random opponent: chance to try a card per step')
    p.add_argument('--save-every', type=int, default=10, help='updates between checkpoints')
    a = p.parse_args(argv)
    train(a.episodes, a.batch, a.opponent, a.init, a.out, a.lr, a.gamma, a.entropy_coef, a.seed,
          a.refresh_every, a.decision_ticks, a.max_ticks, a.team, a.shuffle, a.p_play, a.save_every,
          a.max_grad_norm or None)


if __name__ == '__main__':
    main()
