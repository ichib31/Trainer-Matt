"""Reinforcement-learning environment around the battle simulator.

Follows the Gymnasium calling convention without depending on it:

    env = RoyaleEnv(opponent=RandomOpponent())
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step((slot, tile))

Observation: the tuple `encode.encode` returns, always from the agent's own point of view.
Action: `(slot, tile)` with slot 0-3 a hand slot and tile 0-575 in the agent's own view
(row * 18 + col, own side at low rows); `None`, `NOOP` or `(NOOP, anything)` waits;
`ABILITY` or `(ABILITY, anything)` presses the hero ability button.
An action the simulator would refuse is turned into a wait and reported in `info["illegal"]`.
"""
from __future__ import annotations

import operator
from typing import Any, Protocol

import numpy as np
import royalesim as rs

from agent import act, legal_masks, tile_to_xy, to_command
from encode import Obs, encode
from model import Policy
from sim import (ABILITY, DEPLOY_REASONS, DRAW, HAND_SIZE, HOG_EQ_DECK, N_CARDS, N_TILES, NOOP, OK,
                 Command, State, get_state, make_battle, new_game)

Action = tuple[int, int] | int | None
Info = dict[str, Any]


class Opponent(Protocol):
    def __call__(self, b: rs.Battle, team: int) -> Command | None: ...


class NoopOpponent:
    """Never plays a card."""

    def __call__(self, b: rs.Battle, team: int) -> Command | None:
        return None


class RandomOpponent:
    """Each decision, with probability `p_play`, tries one random card on one random tile."""

    def __init__(self, p_play: float = 0.5, seed: int = 0) -> None:
        self.p_play = p_play
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, b: rs.Battle, team: int) -> Command | None:
        if self.rng.random() >= self.p_play:
            return None
        slot = int(self.rng.integers(HAND_SIZE))
        x, y = tile_to_xy(int(self.rng.integers(N_TILES)), team)
        if b.check_deploy(team, slot, x, y) == OK:
            return (team, slot, x, y)
        return None


class PolicyOpponent:
    """Plays a (usually frozen) policy network; used for self-play."""

    def __init__(self, policy: Policy, greedy: bool = False) -> None:
        self.policy = policy
        self.greedy = greedy

    def __call__(self, b: rs.Battle, team: int) -> Command | None:
        return act(self.policy, team, b, self.greedy)


def towers_lost(player: dict) -> float:
    """Tower health lost so far, 0.0 (untouched) to 3.0 (all three towers down)."""
    return sum(1 - hp / mx for hp, mx in zip(player['tower_hp'], player['tower_max_hp']))


DECK_SIZE = 8


def _check_deck(deck: list[int], name: str) -> list[int]:
    """A copy of `deck`, which must be 8 distinct catalogue ids (the simulator accepts anything)."""
    deck = [int(c) for c in deck]
    if len(deck) != DECK_SIZE or len(set(deck)) != DECK_SIZE or not all(0 <= c < N_CARDS for c in deck):
        raise ValueError(f"{name} must be {DECK_SIZE} distinct card ids in 0-{N_CARDS - 1}, got {deck}")
    return deck


class RoyaleEnv:
    def __init__(self, deck: list[int] | None = None, opp_deck: list[int] | None = None,
                 opponent: Opponent | None = None, team: int = 0, decision_ticks: int = 10,
                 shuffle: int = 1, win_reward: float = 1.0, tower_reward: float = 1.0,
                 illegal_penalty: float = 0.0, max_ticks: int | None = None) -> None:
        """
        deck / opp_deck: catalogue card ids (default: the Hog-Earthquake deck for both).
        opponent:        callable `(battle, team) -> command or None` (default: never plays).
        team:            which simulator side the agent controls (0 or 1).
        decision_ticks:  simulator ticks per step (20 ticks = 1 second).
        shuffle:         0 fixed hands, 1 independent shuffles, 2 both sides get the same shuffle.
        Reward per step: tower_reward * (enemy tower health removed - own tower health removed,
        each in towers), plus +win_reward / -win_reward when the game ends (0 for a draw),
        minus illegal_penalty for an action the simulator refuses.
        max_ticks:       end the episode early (truncated) once this tick is reached.
        """
        if team not in (0, 1):
            raise ValueError(f"team must be 0 or 1, got {team}")
        if decision_ticks < 1:
            raise ValueError(f"decision_ticks must be at least 1, got {decision_ticks}")
        if shuffle not in (0, 1, 2):
            raise ValueError(f"shuffle must be 0, 1 or 2, got {shuffle}")
        if max_ticks is not None and max_ticks < 1:
            raise ValueError(f"max_ticks must be at least 1 (or None), got {max_ticks}")
        self.team = team
        self.deck = _check_deck(HOG_EQ_DECK if deck is None else deck, 'deck')
        self.opp_deck = _check_deck(self.deck if opp_deck is None else opp_deck, 'opp_deck')
        self.opponent: Opponent = opponent or NoopOpponent()
        self.decision_ticks = decision_ticks
        self.shuffle = shuffle
        self.win_reward = win_reward
        self.tower_reward = tower_reward
        self.illegal_penalty = illegal_penalty
        self.max_ticks = max_ticks
        self.b = make_battle()
        self.state: State | None = None
        self.done = True
        self._seeds = np.random.default_rng()
        self._masks: tuple[np.ndarray, np.ndarray] | None = None

    # -- helpers ---------------------------------------------------------------------------

    def _decks(self) -> list[list[int]]:
        return [self.deck, self.opp_deck] if self.team == 0 else [self.opp_deck, self.deck]

    def _require_state(self) -> State:
        if self.state is None:
            raise RuntimeError("call reset() before using the environment")
        return self.state

    def _info(self, **extra: Any) -> Info:
        s = self._require_state()
        me, op = s['players'][self.team], s['players'][1 - self.team]
        info: Info = {
            'tick': s['tick'], 'winner': s['winner'], 'elixir': me['elixir_milli'] / 1000,
            'crowns': (me['crowns'], op['crowns']), 'card_mask': self.action_masks()[0],
        }
        info.update(extra)
        return info

    def action_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """(card_mask [6], tile_masks [4, 576]) for the current state, True = allowed."""
        s = self._require_state()
        if self._masks is None:
            self._masks = legal_masks(self.b, self.team, s['players'][self.team])
        return self._masks

    def _parse(self, action: Action) -> tuple[int, int]:
        if action is None:
            return NOOP, 0
        if isinstance(action, (int, np.integer)):
            if action not in (NOOP, ABILITY):
                raise ValueError(f"a bare action must be NOOP ({NOOP}) or ABILITY ({ABILITY}), got {action}")
            return int(action), 0
        try:
            slot, tile = (operator.index(v) for v in action)  # exactly two integers
        except (TypeError, ValueError):
            raise ValueError(f"an action must be None, NOOP, ABILITY or a (slot, tile) pair of ints, "
                             f"got {action!r}") from None
        if not 0 <= slot <= ABILITY:
            raise ValueError(f"slot must be 0-{ABILITY}, got {slot}")
        if slot < HAND_SIZE and not 0 <= tile < N_TILES:
            raise ValueError(f"tile must be 0-{N_TILES - 1}, got {tile}")
        return slot, tile

    # -- Gymnasium-style API ---------------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[Obs, Info]:
        if seed is None:
            seed = int(self._seeds.integers(2**31))
        self.seed = seed
        new_game(self.b, self._decks(), seed=seed, shuffle=self.shuffle)
        if hasattr(self.opponent, 'reset'):
            self.opponent.reset(seed)
        self.state = get_state(self.b)
        self.done = False
        self._masks = None
        return encode(self.team, self.state), self._info()

    def step(self, action: Action) -> tuple[Obs, float, bool, bool, Info]:
        before = self._require_state()
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        slot, tile = self._parse(action)

        cmds: list[Command] = []
        illegal: str | None = None
        played: int | None = None
        cmd = to_command(self.team, slot, tile)
        if cmd is not None:
            reason = self.b.check_deploy(*cmd)
            if reason == OK:
                cmds.append(cmd)
                played = before['players'][self.team]['hand'][slot] if slot < HAND_SIZE else None
            else:
                illegal = DEPLOY_REASONS[reason]
        opp_cmd = self.opponent(self.b, 1 - self.team)
        if opp_cmd is not None:
            cmds.append(opp_cmd)

        self.b.step(cmds, self.decision_ticks)
        s = self.state = get_state(self.b)
        self._masks = None

        me, op = s['players'][self.team], s['players'][1 - self.team]
        me0, op0 = before['players'][self.team], before['players'][1 - self.team]
        reward = self.tower_reward * ((towers_lost(op) - towers_lost(op0))
                                      - (towers_lost(me) - towers_lost(me0)))
        if illegal is not None:
            reward -= self.illegal_penalty
        terminated = bool(s['game_over'])
        if terminated and s['winner'] != DRAW:
            reward += self.win_reward if s['winner'] == self.team else -self.win_reward
        truncated = (not terminated and self.max_ticks is not None and s['tick'] >= self.max_ticks)
        self.done = terminated or truncated
        return (encode(self.team, s), float(reward), terminated, truncated,
                self._info(illegal=illegal, played=played, ability=cmd is not None and slot == ABILITY
                           and illegal is None))
