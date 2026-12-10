from __future__ import annotations

import numpy as np
import royalesim as rs
import torch

from sim import ARENA_W, ARENA_H, MAX_TICKS, State

# (glob [9], units [64, 5], unit_ids [64], hand_ids [4], next_card_id)
Obs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int64]

F: dict[str, int] = {name: i for i, name in enumerate(rs.ENTITY_FIELDS)}
MAX_UNITS = 64
GLOB_DIM = 9
UNIT_DIM = 5
TOWER_KINDS = (2, 3)  # king and princess towers: already described by the tower HP features


def encode(team: int, s: State) -> Obs:
    """Describe the battle from `team`'s point of view (own side at the bottom)."""
    me = s['players'][team]
    op = s['players'][1 - team]

    my_elixir = me["elixir_milli"] / 10000
    time_elapsed = min(s['tick'] / MAX_TICKS, 1.0)  # the simulator runs a little past MAX_TICKS before ending
    overtime = 1 if s['overtime'] else 0
    L, R = (1, 2) if team == 0 else (2, 1)
    left_tower = me['tower_hp'][L] / me['tower_max_hp'][L]
    right_tower = me['tower_hp'][R] / me['tower_max_hp'][R]
    king_tower = me['tower_hp'][0] / me['tower_max_hp'][0]

    op_left_tower = op['tower_hp'][L] / op['tower_max_hp'][L]
    op_right_tower = op['tower_hp'][R] / op['tower_max_hp'][R]
    op_king_tower = op['tower_hp'][0] / op['tower_max_hp'][0]

    units = np.zeros((MAX_UNITS, UNIT_DIM), dtype=np.float32)
    unit_ids = np.zeros(MAX_UNITS, dtype=np.int64)

    e = 0
    for i in s['entities']:
        if i[F['kind']] in TOWER_KINDS:
            continue
        if e == MAX_UNITS:
            break

        x = i[F['x']] / ARENA_W
        y = i[F['y']] / ARENA_H
        if team == 1:
            x, y = 1 - x, 1 - y
        flying = 1 if i[F['flying']] else 0
        mine = 1 if i[F['team']] == team else 0
        hp_frac = i[F['hp']] / max(1, i[F['max_hp']])

        unit_ids[e] = i[F['unit_type']] + 1  # 0 is padding
        units[e] = [mine, x, y, hp_frac, flying]
        e += 1

    hand_ids = np.array([c + 1 for c in me['hand']], dtype=np.int64)  # empty slot (-1) -> padding
    next_card_id = np.int64(me['next_card'] + 1)

    glob = np.array([my_elixir, time_elapsed, overtime, left_tower, right_tower, king_tower,
                     op_left_tower, op_right_tower, op_king_tower], dtype=np.float32)

    return glob, units, unit_ids, hand_ids, next_card_id


def to_tensor(g: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(g).float().unsqueeze(0)


def to_tensor_ids(c: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(c).long().unsqueeze(0)
