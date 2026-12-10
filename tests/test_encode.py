from __future__ import annotations

import copy

import numpy as np
import royalesim as rs
import torch

from encode import F, GLOB_DIM, MAX_UNITS, TOWER_KINDS, UNIT_DIM, Obs, encode, to_tensor, to_tensor_ids
from sim import (ARENA_H, ARENA_W, HAND_SIZE, HOG_EQ_DECK, MAX_TICKS, N_CARDS, N_UNIT_TYPES, NAME_TO_ID,
                 UNIT_TYPES, State, get_state, make_battle)

HOG = NAME_TO_ID['HogRider']
X, Y = 63000, 207000  # a point on team 0's left side


def start(spawns: list[tuple[int, int, int, int, int]] | None = None,
          tower_hp: list[list[int]] | None = None, shuffle: int = 2,
          elixir: tuple[int, int] = (5000, 5000)) -> rs.Battle:
    b = make_battle()
    b.reset(seed=0, decks=[HOG_EQ_DECK, HOG_EQ_DECK], shuffle=shuffle, start_tick=0,
            elixir_milli=list(elixir), tower_hp=tower_hp, spawns=spawns or [])
    return b


def mirrored_state() -> State:
    """One Hog Rider per side, placed at 180°-rotated points; both players hold the same hand."""
    return get_state(start([(0, HOG, X, Y, -1), (1, HOG, ARENA_W - X, ARENA_H - Y, -1)]))


def rows(obs: Obs) -> list[tuple[int, tuple[float, ...]]]:
    """The real unit rows of an observation, order-independent."""
    _, units, unit_ids, _, _ = obs
    return sorted((int(i), tuple(float(v) for v in u)) for i, u in zip(unit_ids, units) if i)


def test_shapes_and_dtypes() -> None:
    glob, units, unit_ids, hand_ids, next_id = encode(0, mirrored_state())
    assert glob.shape == (GLOB_DIM,) == (9,) and glob.dtype == np.float32
    assert units.shape == (MAX_UNITS, UNIT_DIM) == (64, 5) and units.dtype == np.float32
    assert unit_ids.shape == (MAX_UNITS,) and unit_ids.dtype == np.int64
    assert hand_ids.shape == (HAND_SIZE,) and hand_ids.dtype == np.int64
    assert isinstance(next_id, np.int64)


def assert_in_range(s: State) -> None:
    for team in (0, 1):
        glob, units, unit_ids, hand_ids, next_id = encode(team, s)
        assert np.isfinite(glob).all() and np.isfinite(units).all()
        assert (glob >= 0).all() and (glob <= 1).all(), (s['tick'], glob)
        assert (units >= 0).all() and (units <= 1).all()
        assert (unit_ids >= 0).all() and (unit_ids <= N_UNIT_TYPES).all()
        assert (hand_ids >= 0).all() and (hand_ids <= N_CARDS).all()
        assert 0 <= next_id <= N_CARDS


def test_features_stay_in_unit_range_during_a_game() -> None:
    """Both sides keep playing slot 0 on their left lane until the game is decided."""
    b = start(shuffle=1)
    s = get_state(b)
    seen_units = 0
    while not s['game_over']:
        for team, y in ((0, Y), (1, ARENA_H - Y)):
            b.step([(team, 0, X, y)], 0)
        b.step([], 150)
        s = get_state(b)
        assert_in_range(s)
        seen_units = max(seen_units, sum(e[F['kind']] not in TOWER_KINDS for e in s['entities']))
    assert seen_units > 0


def test_time_feature_stays_in_range_through_the_overtime_tail() -> None:
    """A game nobody plays runs a little past MAX_TICKS (to about tick 6148) before it ends as a draw."""
    b = start()
    b.step([], MAX_TICKS - 100)
    s = get_state(b)
    while not s['game_over']:
        b.step([], 10)
        s = get_state(b)
        assert_in_range(s)
    assert s['tick'] > MAX_TICKS  # the tail this test is about really exists
    assert encode(0, s)[0][1] == 1


def test_global_features_at_start() -> None:
    s = get_state(start(elixir=(5000, 2000)))
    glob0, glob1 = encode(0, s)[0], encode(1, s)[0]
    np.testing.assert_allclose(glob0, [0.5, 0, 0, 1, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(glob1, [0.2, 0, 0, 1, 1, 1, 1, 1, 1])


def test_time_and_overtime_features() -> None:
    b = start()
    b.step([], 3000)
    s = get_state(b)
    glob = encode(0, s)[0]
    assert glob[1] == np.float32(0.5) and glob[2] == 0
    b.step([], 1000)
    s = get_state(b)
    assert s['overtime'] and not s['game_over']
    assert encode(0, s)[0][2] == 1


def test_ids_are_shifted_by_one() -> None:
    s = mirrored_state()
    me = s['players'][0]
    _, _, unit_ids, hand_ids, next_id = encode(0, s)
    assert hand_ids.tolist() == [c + 1 for c in me['hand']]
    assert next_id == me['next_card'] + 1
    hog_units = [e for e in s['entities'] if e[F['kind']] not in TOWER_KINDS]
    assert len(hog_units) == 2
    assert unit_ids[:2].tolist() == [e[F['unit_type']] + 1 for e in hog_units]
    assert UNIT_TYPES[int(unit_ids[0]) - 1] == 'HogRider'
    assert (unit_ids[2:] == 0).all()


def test_empty_board_is_all_padding() -> None:
    s = get_state(start())
    assert len(s['entities']) == 6  # the crown towers are on the board...
    _, units, unit_ids, _, _ = encode(0, s)
    assert not unit_ids.any() and not units.any()  # ...but never in the unit rows


def test_towers_are_excluded_from_unit_rows() -> None:
    s = mirrored_state()
    tower_types = {e[F['unit_type']] + 1 for e in s['entities'] if e[F['kind']] in TOWER_KINDS}
    assert len(tower_types) == 2  # king and princess
    for team in (0, 1):
        _, _, unit_ids, _, _ = encode(team, s)
        assert int((unit_ids != 0).sum()) == 2
        assert not tower_types & set(unit_ids.tolist())


def test_unit_row_contents() -> None:
    s = get_state(start([(0, HOG, X, Y, 500)]))
    _, units, _, _, _ = encode(0, s)
    hog = next(e for e in s['entities'] if e[F['kind']] not in TOWER_KINDS)
    mine, x, y, hp_frac, flying = units[0]
    assert mine == 1 and flying == 0
    assert x == np.float32(X / ARENA_W) and y == np.float32(Y / ARENA_H)
    assert hp_frac == np.float32(500 / hog[F['max_hp']]) and 0 < hp_frac < 1


def test_flying_flag() -> None:
    s = get_state(start([(0, NAME_TO_ID['Balloon'], X, Y, -1), (0, HOG, X + 36000, Y, -1)]))
    flying = {UNIT_TYPES[int(i) - 1]: float(u[4]) for u, i in zip(*encode(0, s)[1:3]) if i}
    assert flying == {'Balloon': 1.0, 'HogRider': 0.0}


def test_perspective_symmetry() -> None:
    """A position that looks the same to both players encodes the same for both."""
    s = mirrored_state()
    obs0, obs1 = encode(0, s), encode(1, s)
    np.testing.assert_array_equal(obs0[0], obs1[0])
    assert rows(obs0) == rows(obs1)
    np.testing.assert_array_equal(obs0[3], obs1[3])
    assert obs0[4] == obs1[4]


def test_perspective_symmetry_with_a_mixed_board() -> None:
    """Several troops (ground, air, damaged) per side, each mirrored by a 180-degree rotation."""
    placed = [(HOG, 63000, 207000, -1), (NAME_TO_ID['Balloon'], 225000, 160000, 400),
              (NAME_TO_ID['Knight'], 171000, 250000, 900), (NAME_TO_ID['Skeletons'], 99000, 130000, -1)]
    spawns = [(0, c, x, y, hp) for c, x, y, hp in placed]
    spawns += [(1, c, ARENA_W - x, ARENA_H - y, hp) for c, x, y, hp in placed]
    s = get_state(start(spawns))
    obs0, obs1 = encode(0, s), encode(1, s)
    assert len(rows(obs0)) >= 2 * len(placed)  # Skeletons spawn as several units
    assert rows(obs0) == rows(obs1)
    assert {r[1][0] for r in rows(obs0)} == {0.0, 1.0}  # both owners present in each view
    np.testing.assert_array_equal(obs0[0], obs1[0])


def test_mine_flag_and_position_flip_between_views() -> None:
    s = get_state(start([(0, HOG, X, Y, -1)]))
    (_, u0, id0, _, _), (_, u1, id1, _, _) = encode(0, s), encode(1, s)
    assert id0[0] == id1[0] != 0
    assert u0[0, 0] == 1 and u1[0, 0] == 0
    np.testing.assert_allclose(u1[0, 1:3], 1 - u0[0, 1:3], rtol=1e-6)
    np.testing.assert_array_equal(u0[0, 3:], u1[0, 3:])
    # the owner sees its unit on its own (low-y) half, on its left; the opponent sees it far and right
    assert u0[0, 1] < 0.5 and u0[0, 2] < 0.5
    assert u1[0, 1] > 0.5 and u1[0, 2] > 0.5


def test_left_right_towers_follow_the_viewer() -> None:
    b = make_battle()
    positions = b.tower_positions()
    full = get_state(start())['players'][0]['tower_max_hp']
    for team in (0, 1):
        for k in (1, 2):
            hp = [list(full), list(full)]
            hp[team][k] = full[k] // 4
            s = get_state(start(tower_hp=hp))
            frac = np.float32(hp[team][k] / full[k])
            x = positions[team][k][0]
            # "left" in a player's own view: low x for team 0, high x for team 1 (rotated board)
            own_left = (x < ARENA_W / 2) == (team == 0)
            own, other = encode(team, s)[0], encode(1 - team, s)[0]
            expect_own = np.ones(GLOB_DIM, dtype=np.float32)
            expect_own[[0, 1, 2]] = [0.5, 0, 0]
            expect_other = expect_own.copy()
            expect_own[3 if own_left else 4] = frac
            # the opponent looks from the other end, so the same tower is on the other side for them
            expect_other[7 if own_left else 6] = frac
            np.testing.assert_array_equal(own, expect_own)
            np.testing.assert_array_equal(other, expect_other)


def test_king_tower_feature() -> None:
    full = get_state(start())['players'][0]['tower_max_hp']
    hp = [list(full), list(full)]
    hp[1][0] = full[0] // 2
    s = get_state(start(tower_hp=hp))
    assert encode(1, s)[0][5] == np.float32(hp[1][0] / full[0])
    assert encode(0, s)[0][8] == np.float32(hp[1][0] / full[0])
    assert encode(0, s)[0][5] == 1


def test_destroyed_tower_encodes_as_zero() -> None:
    full = get_state(start())['players'][0]['tower_max_hp']
    hp = [list(full), list(full)]
    hp[0][1] = 0
    glob = encode(0, get_state(start(tower_hp=hp)))[0]
    assert np.isfinite(glob).all()
    assert sorted(glob[3:5].tolist()) == [0.0, 1.0]


def test_more_than_max_units_truncates() -> None:
    s = mirrored_state()
    troops = [e for e in s['entities'] if e[F['kind']] not in TOWER_KINDS]
    big = copy.deepcopy(s)
    big['entities'] = s['entities'] + troops * 50  # 102 troops plus the towers
    _, units, unit_ids, _, _ = encode(0, big)
    assert units.shape == (MAX_UNITS, UNIT_DIM)
    assert (unit_ids != 0).all()
    exactly = copy.deepcopy(s)
    exactly['entities'] = troops * (MAX_UNITS // 2)
    assert (encode(0, exactly)[2] != 0).all()


def test_empty_hand_slot_and_next_card_map_to_padding() -> None:
    s = copy.deepcopy(mirrored_state())
    s['players'][0]['hand'][2] = -1
    s['players'][0]['next_card'] = -1
    _, _, _, hand_ids, next_id = encode(0, s)
    assert hand_ids[2] == 0 and next_id == 0
    assert (np.delete(hand_ids, 2) > 0).all()


def test_opponent_hidden_information_is_not_encoded() -> None:
    """Only the viewer's own elixir and hand are in the observation."""
    a = get_state(start(shuffle=1, elixir=(5000, 1000)))
    b = get_state(start(shuffle=1, elixir=(5000, 9000)))
    b['players'][1]['hand'] = list(reversed(b['players'][1]['hand']))
    for x, y in zip(encode(0, a), encode(0, b)):
        np.testing.assert_array_equal(x, y)


def test_encode_does_not_modify_the_state() -> None:
    s = mirrored_state()
    before = copy.deepcopy(s)
    encode(0, s)
    encode(1, s)
    assert s == before


def test_to_tensor_helpers() -> None:
    glob, units, unit_ids, hand_ids, _ = encode(0, mirrored_state())
    g, u = to_tensor(glob), to_tensor(units)
    assert g.shape == (1, GLOB_DIM) and g.dtype == torch.float32
    assert u.shape == (1, MAX_UNITS, UNIT_DIM) and u.dtype == torch.float32
    ids, hand = to_tensor_ids(unit_ids), to_tensor_ids(hand_ids)
    assert ids.shape == (1, MAX_UNITS) and ids.dtype == torch.int64
    assert hand.shape == (1, HAND_SIZE) and hand.dtype == torch.int64
    assert to_tensor(units.astype(np.float16)).dtype == torch.float32
    assert to_tensor_ids(unit_ids.astype(np.int16)).dtype == torch.int64
