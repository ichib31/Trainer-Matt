"""Play one game and print the result.

    python main.py                                   # untrained policy vs a random player
    python main.py --policy policy_il.pt --opponent self --seed 3
"""
from __future__ import annotations

import argparse

from agent import choose
from env import NoopOpponent, Opponent, PolicyOpponent, RandomOpponent, RoyaleEnv
from model import load_policy
from sim import DRAW


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", help="checkpoint to load (default: untrained network)")
    ap.add_argument("--opponent", choices=["random", "noop", "self"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="always take the most likely move")
    args = ap.parse_args()

    policy = load_policy(args.policy)
    opponents: dict[str, Opponent] = {"random": RandomOpponent(), "noop": NoopOpponent(),
                                      "self": PolicyOpponent(policy)}
    opponent = opponents[args.opponent]
    env = RoyaleEnv(opponent=opponent)
    obs, info = env.reset(seed=args.seed)
    total, plays, done = 0.0, 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(
            choose(policy, obs, *env.action_masks(), greedy=args.greedy))
        total += reward
        plays += info["played"] is not None
        done = terminated or truncated

    result = "draw" if info["winner"] == DRAW else ("win" if info["winner"] == env.team else "loss")
    mine, theirs = info["crowns"]
    print(f"{result}: crowns {mine}-{theirs}, {plays} cards played, "
          f"{info['tick'] / 20:.0f}s, total reward {total:+.2f}")


if __name__ == "__main__":
    main()
