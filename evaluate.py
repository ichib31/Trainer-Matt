"""Play a policy against an opponent and report wins, draws, losses, reward and crowns.

    python evaluate.py --policy policy_il.pt --opponent random --games 50

Game i uses environment seed `seed + i`, and torch's random state is seeded from `seed` (and
restored afterwards), so a run repeats exactly for the same arguments.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

import torch

from env import Opponent, RoyaleEnv
from model import Policy, load_policy
from train_rl import make_opponent, run_episode


def evaluate(policy: Policy, opponent: str | Opponent, games: int, seed: int = 0, greedy: bool = False,
             team: int = 0, decision_ticks: int = 10, max_ticks: int | None = None, shuffle: int = 1,
             p_play: float = 0.5) -> dict[str, Any]:
    """Play `games` games; returns counts and averages from the policy's side.

    opponent: an Opponent callable, or 'random', 'noop', 'self' or a .pt checkpoint path.
    A game cut short by max_ticks (no winner yet) counts as a draw and also in 'unfinished'.
    """
    opp = make_opponent(opponent, seed, policy, p_play) if isinstance(opponent, str) else opponent
    env = RoyaleEnv(opponent=opp, team=team, decision_ticks=decision_ticks, max_ticks=max_ticks,
                    shuffle=shuffle)
    wins = draws = losses = unfinished = 0
    totals: list[float] = []
    crowns_for: list[int] = []
    crowns_against: list[int] = []
    was_training = policy.training
    policy.eval()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        for i in range(games):
            ep = run_episode(env, policy, seed=seed + i, greedy=greedy)
            winner = ep.info['winner']
            if winner == team:
                wins += 1
            elif winner == 1 - team:
                losses += 1
            else:
                draws += 1
                unfinished += winner not in (0, 1, 2)
            totals.append(ep.total)
            crowns_for.append(ep.info['crowns'][0])
            crowns_against.append(ep.info['crowns'][1])
    policy.train(was_training)

    def mean(xs: list[float] | list[int]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return {
        'games': games, 'wins': wins, 'draws': draws, 'losses': losses, 'unfinished': unfinished,
        'win_rate': wins / games if games else 0.0, 'mean_reward': mean(totals),
        'mean_crowns_for': mean(crowns_for), 'mean_crowns_against': mean(crowns_against),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', default=None, help='checkpoint to evaluate (default: untrained policy)')
    p.add_argument('--opponent', default='random', help="'random', 'noop', 'self' or a .pt checkpoint")
    p.add_argument('--games', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--greedy', action='store_true',
                   help='always take the most likely move (a cloned policy then mostly waits: '
                        'waiting is the most likely choice at almost every moment)')
    p.add_argument('--team', type=int, default=0, choices=(0, 1))
    p.add_argument('--decision-ticks', type=int, default=10)
    p.add_argument('--max-ticks', type=int, default=None)
    p.add_argument('--shuffle', type=int, default=1, choices=(0, 1, 2))
    p.add_argument('--p-play', type=float, default=0.5, help='random opponent: chance to try a card per step')
    a = p.parse_args(argv)
    result = evaluate(load_policy(a.policy), a.opponent, a.games, a.seed, a.greedy, a.team,
                      a.decision_ticks, a.max_ticks, a.shuffle, a.p_play)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
