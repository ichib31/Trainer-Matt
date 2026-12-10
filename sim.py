"""Shared simulator setup: one place for the card table, board geometry and deck."""
from __future__ import annotations

import json
from typing import Any

import royalesim as rs

State = dict[str, Any]  # decoded `Battle.state_json()`
Command = tuple[int, int, int, int]  # (team, hand slot or ability button, x, y) in simulator units

OV: dict[str, str] = {"cards.CARD_TABLE": json.dumps("client160635007_20261103")}


def make_battle() -> rs.Battle:
    return rs.Battle(None, [[0, 1, 2], [0, 1, 2]], calibration_overrides=OV)


_b = make_battle()
CATALOGUE: list[list[Any]] = json.loads(_b.catalogue_json())
CARD_NAMES: list[str] = [row[0] for row in CATALOGUE]
NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CARD_NAMES)}
UNIT_TYPES: list[str] = json.loads(_b.unit_types_json())
N_CARDS: int = len(CARD_NAMES)
N_UNIT_TYPES: int = len(UNIT_TYPES)

ROWS, COLS = 32, 18
N_TILES: int = ROWS * COLS
T: int = rs.SUBTILE  # simulator units per tile
ARENA_W, ARENA_H = COLS * T, ROWS * T
HAND_SIZE: int = rs.HAND_SIZE
NOOP: int = HAND_SIZE  # index of the "wait" choice in the policy's card head
ABILITY: int = HAND_SIZE + 1  # index of the "use hero ability" choice
N_CHOICES: int = HAND_SIZE + 2
ABILITY_SLOT: int = HAND_SIZE  # simulator command slot of the first ability button
MAX_TICKS = 6000  # regular time + overtime, 20 ticks per second
DEPLOY_REASONS: list[str] = list(rs.DEPLOY_REASONS)
OK: int = DEPLOY_REASONS.index("OK")
DRAW = 2  # `winner` value the simulator reports for a draw

HOG_EQ_NAMES: list[str] = ['HogRider', 'Earthquake', 'Cannon', 'Firecracker',
                           'MightyMiner', 'Skeletons', 'ElectroSpirit', 'Log']
HOG_EQ_DECK: list[int] = [NAME_TO_ID[n] for n in HOG_EQ_NAMES]


def new_game(b: rs.Battle, decks: list[list[int]], seed: int = 0, shuffle: int = 1,
             elixir_milli: int = 5000, **kwargs: Any) -> rs.Battle:
    """Start a standard battle: 5 elixir each, full towers, empty board."""
    b.reset(seed=seed, decks=decks, shuffle=shuffle, start_tick=0,
            elixir_milli=[elixir_milli, elixir_milli], tower_hp=None, spawns=[], **kwargs)
    return b


def get_state(b: rs.Battle) -> State:
    return json.loads(b.state_json())
