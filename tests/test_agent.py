from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import royalesim as rs
import torch

from agent import (act, affordable, choose, legal_masks, masked, obs_to_tensors, sample, tile_mask, tile_to_xy,
                   to_command, xy_to_tile)
from encode import GLOB_DIM, MAX_UNITS, UNIT_DIM, encode
from model import Policy
from sim import (ABILITY, ABILITY_SLOT, ARENA_H, ARENA_W, COLS, HAND_SIZE, HOG_EQ_DECK, N_CHOICES, N_TILES, NAME_TO_ID,
                 NOOP, OK, ROWS, T, get_state, make_battle, new_game)

TROOP_SPOT = (171000, 207000)  # a valid troop spot for team 0
MINER_FIRST = [NAME_TO_ID[n] for n in ['MightyMiner', 'Earthquake', 'Cannon', 'Firecracker', 'HogRider',
                                       'Skeletons', 'ElectroSpirit', 'Log']]


def fresh(seed: int = 0, shuffle: int = 1, deck: list[int] = HOG_EQ_DECK) -> rs.Battle:
    return new_game(make_battle(), [deck, deck], seed=seed, shuffle=shuffle)


def policy(seed: int = 0) -> Policy:
    torch.manual_seed(seed)
    return Policy()


# ---------------------------------------------------------------- geometry

@pytest.mark.parametrize("team", [0, 1])
def test_tile_round_trip_inside_arena(team: int) -> None:
    points = set()
    for tile in range(N_TILES):
        x, y = tile_to_xy(tile, team)
        assert 0 <= x < ARENA_W and 0 <= y < ARENA_H
        assert xy_to_tile(x, y, team) == tile
        points.add((x, y))
        # every point of the tile, not only its centre, maps back to it
        left, bottom = x - T // 2, y - T // 2
        for px, py in ((left, bottom), (left + T - 1, bottom + T - 1)):
            assert xy_to_tile(px, py, team) == tile
    assert len(points) == N_TILES


@pytest.mark.parametrize("team", [0, 1])
def test_xy_to_tile_clamps_points_outside_the_arena(team: int) -> None:
    for x, y in ((-1, -1), (ARENA_W, ARENA_H), (-10 * T, ARENA_H + 10 * T), (ARENA_W * 2, 0)):
        assert 0 <= xy_to_tile(x, y, team) < N_TILES
    corners = {xy_to_tile(x, y, team) for x, y in ((-1, -1), (ARENA_W, -1), (-1, ARENA_H), (ARENA_W, ARENA_H))}
    assert corners == {0, COLS - 1, N_TILES - COLS, N_TILES - 1}


def test_team_one_view_is_the_180_degree_rotation() -> None:
    for tile in range(N_TILES):
        x0, y0 = tile_to_xy(tile, 0)
        assert tile_to_xy(tile, 1) == (ARENA_W - x0, ARENA_H - y0)
        assert xy_to_tile(ARENA_W - x0, ARENA_H - y0, 1) == tile
    # tile 0 is the own-side corner for both players: low y for team 0, high y for team 1
    assert tile_to_xy(0, 0) == (T // 2, T // 2)
    assert tile_to_xy(0, 1) == (ARENA_W - T // 2, ARENA_H - T // 2)
    assert tile_to_xy(N_TILES - 1, 0) == (ARENA_W - T // 2, ARENA_H - T // 2)
    assert ROWS * COLS == N_TILES


# ---------------------------------------------------------------- masks

def player(elixir: int, costs: list[int]) -> dict[str, Any]:
    return {'elixir_milli': elixir, 'hand_costs': costs}


def test_affordable() -> None:
    assert affordable(player(3000, [3, 4, 1, 2])).tolist() == [True, False, True, True]
    assert affordable(player(2999, [3, 4, 1, 2])).tolist() == [False, False, True, True]
    assert affordable(player(0, [1, 1, 1, 1])).tolist() == [False] * 4
    assert affordable(player(10000, [10, 9, 1, 0])).tolist() == [True] * 4
    # -1 marks an unplayable slot, whatever the elixir
    assert affordable(player(10000, [-1, 3, -1, -1])).tolist() == [False, True, False, False]
    assert affordable(player(0, [-1] * 4)).tolist() == [False] * 4
    assert affordable(player(3000, [3, 4, 1, 2])).dtype == bool


def assert_masks_match_simulator(b: rs.Battle, team: int) -> tuple[np.ndarray, np.ndarray]:
    me = get_state(b)['players'][team]
    cards, tiles = legal_masks(b, team, me)
    assert cards.shape == (N_CHOICES,) and cards.dtype == bool
    assert tiles.shape == (HAND_SIZE, N_TILES) and tiles.dtype == bool
    for slot in range(HAND_SIZE):
        expect = np.array([b.check_deploy(team, slot, *tile_to_xy(t, team)) == OK for t in range(N_TILES)])
        np.testing.assert_array_equal(tile_mask(b, team, slot), expect)
        np.testing.assert_array_equal(tiles[slot], expect)
        assert cards[slot] == expect.any()
    assert cards[NOOP]
    assert cards[ABILITY] == (b.check_deploy(team, ABILITY_SLOT, 0, 0) == OK)
    return cards, tiles


def test_masks_agree_with_check_deploy_over_a_game() -> None:
    b = fresh(seed=4)
    p = policy(4)
    some_card_legal = False
    for _ in range(60):
        s = get_state(b)
        if s['game_over']:
            break
        cmds = []
        for team in (0, 1):
            cards, _ = assert_masks_match_simulator(b, team)
            some_card_legal |= bool(cards[:HAND_SIZE].any())
            cmd = act(p, team, b)
            if cmd is not None:
                cmds.append(cmd)
        b.step(cmds, 30)
    assert some_card_legal


def test_masks_with_low_elixir() -> None:
    b = make_battle()
    b.reset(seed=0, decks=[HOG_EQ_DECK, HOG_EQ_DECK], shuffle=0, start_tick=100, elixir_milli=[0, 10000],
            tower_hp=None, spawns=[])
    poor, _ = assert_masks_match_simulator(b, 0)
    rich, _ = assert_masks_match_simulator(b, 1)
    assert poor.tolist() == [False] * HAND_SIZE + [True, False]
    assert rich[:HAND_SIZE].all()


def test_only_wait_is_legal_at_tick_zero() -> None:
    b = fresh()
    for team in (0, 1):
        cards, tiles = assert_masks_match_simulator(b, team)
        assert cards.tolist() == [False] * HAND_SIZE + [True, False]
        assert not tiles.any()
        for seed in range(5):
            assert act(policy(seed), team, b) is None
            assert act(policy(seed), team, b, greedy=True) is None


def test_ability_becomes_legal_once_the_mighty_miner_is_on_the_board() -> None:
    b = fresh(shuffle=0, deck=MINER_FIRST)
    b.step([], 100)
    assert not legal_masks(b, 0, get_state(b)['players'][0])[0][ABILITY]
    assert b.step([(0, 0, *TROOP_SPOT)], 0)[0][1] == OK
    b.step([], 20)
    cards, tiles = assert_masks_match_simulator(b, 0)
    assert cards[ABILITY]
    assert not legal_masks(b, 1, get_state(b)['players'][1])[0][ABILITY]  # team 1 has no hero out
    # choosing the ability turns into a command the simulator accepts
    only_ability = np.zeros(N_CHOICES, dtype=bool)
    only_ability[ABILITY] = True
    slot, _ = choose(policy(), encode(0, get_state(b)), only_ability, tiles)
    cmd = to_command(0, slot, 0)
    assert cmd == (0, ABILITY_SLOT, 0, 0)
    assert b.check_deploy(*cmd) == OK
    assert b.step([cmd], 0)[0][1] == OK


# ---------------------------------------------------------------- sampling

def test_masked_sets_illegal_scores_to_minus_infinity() -> None:
    scores = torch.tensor([1.0, 2.0, 3.0])
    out = masked(scores, np.array([True, False, True]))
    assert out.tolist() == [1.0, -float('inf'), 3.0]
    assert scores.tolist() == [1.0, 2.0, 3.0]  # input untouched
    assert masked(scores, torch.tensor([False, True, False])).tolist() == [-float('inf'), 2.0, -float('inf')]


def test_sample_never_returns_a_masked_choice() -> None:
    gen = np.random.default_rng(0)
    torch.manual_seed(0)
    for n in (N_CHOICES, N_TILES):
        for _ in range(20):
            legal = gen.random(n) < 0.3
            legal[gen.integers(n)] = True
            scores = torch.from_numpy(gen.normal(0, 5, n).astype(np.float32))
            scores[~torch.from_numpy(legal)] += 50  # tempt it with the masked choices
            picks = {sample(scores, legal) for _ in range(100)}
            assert all(legal[p] for p in picks)
            best = int(np.flatnonzero(legal)[np.argmax(scores.numpy()[legal])])
            assert sample(scores, legal, greedy=True) == best


def test_sample_reaches_every_legal_choice() -> None:
    torch.manual_seed(1)
    legal = np.array([True, False, True, True, False, True])
    picks = {sample(torch.zeros(N_CHOICES), legal) for _ in range(500)}
    assert picks == {0, 2, 3, 5}


def test_sample_with_a_single_legal_choice() -> None:
    legal = np.zeros(N_TILES, dtype=bool)
    legal[123] = True
    scores = torch.randn(N_TILES)
    assert sample(scores, legal) == 123
    assert sample(scores, legal, greedy=True) == 123


# ---------------------------------------------------------------- commands

@pytest.mark.parametrize("team", [0, 1])
def test_to_command(team: int) -> None:
    assert to_command(team, NOOP, 17) is None
    assert to_command(team, ABILITY, 17) == (team, ABILITY_SLOT, 0, 0)
    for slot in range(HAND_SIZE):
        for tile in (0, 17, 300, N_TILES - 1):
            assert to_command(team, slot, tile) == (team, slot, *tile_to_xy(tile, team))


def test_obs_to_tensors_shapes() -> None:
    g, u, uid, hid, nid = obs_to_tensors(encode(0, get_state(fresh())))
    assert g.shape == (1, GLOB_DIM) and g.dtype == torch.float32
    assert u.shape == (1, MAX_UNITS, UNIT_DIM) and u.dtype == torch.float32
    assert uid.shape == (1, MAX_UNITS) and uid.dtype == torch.int64
    assert hid.shape == (1, HAND_SIZE) and hid.dtype == torch.int64
    assert nid.shape == (1,) and nid.dtype == torch.int64


def test_choose_respects_masks() -> None:
    b = fresh(seed=2)
    b.step([], 300)
    s = get_state(b)
    obs = encode(0, s)
    cards, tiles = legal_masks(b, 0, s['players'][0])
    assert cards[:HAND_SIZE].any()
    p = policy()
    for greedy in (False, True):
        for _ in range(30):
            slot, tile = choose(p, obs, cards, tiles, greedy)
            assert cards[slot]
            if slot < HAND_SIZE:
                assert tiles[slot, tile]
            else:
                assert tile == 0
    # forced to play: never picks "wait"
    no_wait = cards.copy()
    no_wait[NOOP] = False
    for _ in range(20):
        assert choose(p, obs, no_wait, tiles)[0] < HAND_SIZE


@pytest.mark.parametrize("greedy", [False, True])
def test_self_play_commands_are_always_legal(greedy: bool) -> None:
    """Two policies play a whole game; every command act() produces is accepted by the simulator."""
    b = fresh(seed=7)
    p0, p1 = policy(0), policy(1)
    played = 0
    s = get_state(b)
    while not s['game_over']:
        cmds = []
        for team, p in ((0, p0), (1, p1)):
            cmd = act(p, team, b, greedy)
            if cmd is not None:
                assert cmd[0] == team
                assert b.check_deploy(*cmd) == OK, (cmd, rs.DEPLOY_REASONS[b.check_deploy(*cmd)])
                cmds.append(cmd)
        for result in b.step(cmds, 20):
            assert result[1] == OK
        played += len(cmds)
        s = get_state(b)
        assert s['tick'] <= 7000
    assert s['game_over'] and s['winner'] in (0, 1, 2)
    assert played > 0
