from __future__ import annotations

import numpy as np
import royalesim as rs
import torch

from encode import Obs, encode, to_tensor, to_tensor_ids
from model import Policy
from sim import (ROWS, COLS, N_TILES, T, HAND_SIZE, NOOP, ABILITY, ABILITY_SLOT, OK, Command,
                 get_state)


def tile_to_xy(tile: int, team: int) -> tuple[int, int]:
    """Tile index in the player's own view -> simulator coordinates (tile centre)."""
    row, col = divmod(tile, COLS)
    if team == 1:
        col, row = COLS - 1 - col, ROWS - 1 - row
    return col * T + T // 2, row * T + T // 2


def xy_to_tile(x: int, y: int, team: int) -> int:
    """Simulator coordinates -> tile index in the player's own view."""
    col = min(max(x // T, 0), COLS - 1)
    row = min(max(y // T, 0), ROWS - 1)
    if team == 1:
        col, row = COLS - 1 - col, ROWS - 1 - row
    return row * COLS + col


def affordable(me: dict) -> np.ndarray:
    """[4] bool: hand slots that hold a playable card the player can pay for."""
    return np.array([0 <= cost * 1000 <= me['elixir_milli'] for cost in me['hand_costs']], dtype=bool)


def tile_mask(b: rs.Battle, team: int, slot: int) -> np.ndarray:
    """[576] bool: tiles (own view) where the simulator accepts this hand slot right now."""
    return np.array([b.check_deploy(team, slot, *tile_to_xy(t, team)) == OK for t in range(N_TILES)],
                    dtype=bool)


def legal_masks(b: rs.Battle, team: int, me: dict) -> tuple[np.ndarray, np.ndarray]:
    """(card_mask [6], tile_masks [4, 576]), True = allowed.

    card_mask covers the 4 hand slots, then "wait" (always allowed), then "use hero ability".
    """
    tiles = np.zeros((HAND_SIZE, N_TILES), dtype=bool)
    for slot in np.flatnonzero(affordable(me)):
        tiles[slot] = tile_mask(b, team, int(slot))
    ability = b.check_deploy(team, ABILITY_SLOT, 0, 0) == OK
    cards = np.append(tiles.any(axis=1), [True, ability])
    return cards, tiles


def to_command(team: int, slot: int, tile: int) -> Command | None:
    """Simulator command for a (slot, tile) choice; None for "wait"."""
    if slot == NOOP:
        return None
    if slot == ABILITY:
        return (team, ABILITY_SLOT, 0, 0)
    x, y = tile_to_xy(tile, team)
    return (team, slot, x, y)


def obs_to_tensors(obs: Obs) -> tuple[torch.Tensor, ...]:
    g, u, uid, hid, nid = obs
    return (to_tensor(g), to_tensor(u), to_tensor_ids(uid), to_tensor_ids(hid),
            torch.tensor([int(nid)]))


def masked(scores: torch.Tensor, legal: np.ndarray | torch.Tensor) -> torch.Tensor:
    return scores.masked_fill(~torch.as_tensor(legal, dtype=torch.bool), -float('inf'))


def sample(scores: torch.Tensor, legal: np.ndarray | torch.Tensor, greedy: bool = False) -> int:
    scores = masked(scores, legal)
    if greedy:
        return int(scores.argmax().item())
    return int(torch.distributions.Categorical(logits=scores).sample().item())


def choose(policy: Policy, obs: Obs, card_mask: np.ndarray, tile_masks: np.ndarray,
           greedy: bool = False) -> tuple[int, int]:
    """Pick (slot, tile) from an encoded observation; the tile only matters for hand slots."""
    with torch.no_grad():
        which, where = policy(*obs_to_tensors(obs))
    slot = sample(which[0], card_mask, greedy)
    if slot >= HAND_SIZE:
        return slot, 0
    return slot, sample(where[0, slot], tile_masks[slot], greedy)


def act(policy: Policy, team: int, b: rs.Battle, greedy: bool = False) -> Command | None:
    """Simulator command for this player, or None to wait."""
    s = get_state(b)
    card_mask, tile_masks = legal_masks(b, team, s['players'][team])
    slot, tile = choose(policy, encode(team, s), card_mask, tile_masks, greedy)
    return to_command(team, slot, tile)
