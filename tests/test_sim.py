from __future__ import annotations

import royalesim as rs

import sim
from sim import (ABILITY, ABILITY_SLOT, ARENA_H, ARENA_W, CARD_NAMES, CATALOGUE, COLS, DEPLOY_REASONS,
                 HAND_SIZE, HOG_EQ_DECK, HOG_EQ_NAMES, MAX_TICKS, N_CARDS, N_CHOICES, N_TILES,
                 N_UNIT_TYPES, NAME_TO_ID, NOOP, OK, ROWS, T, UNIT_TYPES, get_state, make_battle,
                 new_game)


def test_vocab_sizes_match_constants() -> None:
    assert N_CARDS == len(CATALOGUE) == len(CARD_NAMES) == len(NAME_TO_ID)
    assert N_UNIT_TYPES == len(UNIT_TYPES) == len(set(UNIT_TYPES))
    assert all(NAME_TO_ID[name] == i for i, name in enumerate(CARD_NAMES))
    assert N_CARDS > 100 and N_UNIT_TYPES > N_CARDS


def test_hog_deck_is_eight_distinct_valid_cards() -> None:
    assert len(HOG_EQ_DECK) == len(HOG_EQ_NAMES) == 8
    assert len(set(HOG_EQ_DECK)) == 8
    assert all(0 <= c < N_CARDS for c in HOG_EQ_DECK)
    assert [CARD_NAMES[c] for c in HOG_EQ_DECK] == HOG_EQ_NAMES


def test_geometry_constants() -> None:
    assert (ROWS, COLS) == (32, 18)
    assert N_TILES == ROWS * COLS == 576
    assert T == rs.SUBTILE == 18000
    assert ARENA_W == COLS * T
    assert ARENA_H == ROWS * T


def test_choice_indices() -> None:
    assert HAND_SIZE == rs.HAND_SIZE == 4
    assert NOOP == HAND_SIZE
    assert ABILITY == HAND_SIZE + 1
    assert N_CHOICES == HAND_SIZE + 2
    assert ABILITY_SLOT == HAND_SIZE
    assert len({NOOP, ABILITY, *range(HAND_SIZE)}) == N_CHOICES


def test_deploy_reasons() -> None:
    assert DEPLOY_REASONS[OK] == "OK"
    assert OK == 0
    assert "TOO_EARLY" in DEPLOY_REASONS and "NOT_ENOUGH_ELIXIR" in DEPLOY_REASONS


def test_make_battle_pins_card_table() -> None:
    b = make_battle()
    assert "160635007" in b.card_table()
    assert "cards.CARD_TABLE" in b.calibration_overrides()


def test_make_battle_returns_independent_battles() -> None:
    a, b = make_battle(), make_battle()
    new_game(a, [HOG_EQ_DECK, HOG_EQ_DECK])
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK])
    a.step([], 50)
    assert get_state(a)['tick'] == 50
    assert get_state(b)['tick'] == 0


def test_new_game_starting_position() -> None:
    b = new_game(make_battle(), [HOG_EQ_DECK, HOG_EQ_DECK], seed=3)
    s = get_state(b)
    assert s['tick'] == 0
    assert not s['game_over'] and not s['overtime']
    assert s['winner'] == -1
    assert s['regular_ticks'] + s['overtime_ticks'] == MAX_TICKS
    for p in s['players']:
        assert p['elixir_milli'] == 5000
        assert p['tower_hp'] == p['tower_max_hp']
        assert len(p['tower_hp']) == 3
        assert p['crowns'] == 0
        assert len(p['hand']) == HAND_SIZE
        assert sorted(p['deck']) == sorted(HOG_EQ_DECK)
        assert set(p['hand']) <= set(HOG_EQ_DECK)
        assert p['next_card'] in HOG_EQ_DECK and p['next_card'] not in p['hand']


def test_new_game_returns_the_battle_and_forwards_kwargs() -> None:
    b = make_battle()
    assert new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], levels=[[14] * 8, [14] * 8], tower_levels=[14, 14]) is b
    high = get_state(b)['players'][0]['tower_max_hp']
    low = get_state(new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK]))['players'][0]['tower_max_hp']
    assert all(h > lo for h, lo in zip(high, low))


def test_new_game_seed_and_shuffle() -> None:
    b = make_battle()

    def hands() -> list[list[int]]:
        return [p['hand'] for p in get_state(b)['players']]

    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], seed=7)
    first = hands()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], seed=7)
    assert hands() == first
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], shuffle=0)
    assert hands() == [HOG_EQ_DECK[:HAND_SIZE]] * 2
    seen: set[tuple[int, ...]] = set()
    for seed in range(10):
        new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], seed=seed)
        seen.add(tuple(sorted(hands()[0])))
    assert len(seen) > 1


def test_get_state_shape() -> None:
    s = get_state(new_game(make_battle(), [HOG_EQ_DECK, HOG_EQ_DECK]))
    for key in ('tick', 'overtime', 'game_over', 'winner', 'regular_ticks', 'overtime_ticks', 'players',
                'entities'):
        assert key in s
    assert len(s['players']) == 2
    for p in s['players']:
        for key in ('team', 'elixir_milli', 'hand', 'hand_costs', 'next_card', 'deck', 'crowns', 'tower_hp',
                    'tower_max_hp', 'abilities'):
            assert key in p
        assert len(p['hand_costs']) == HAND_SIZE
        assert p['hand_costs'] == [CATALOGUE[c][2] for c in p['hand']]  # whole elixir, from the catalogue
    assert [p['team'] for p in s['players']] == [0, 1]
    # six crown towers and nothing else on a fresh board
    assert len(s['entities']) == 6
    assert all(len(e) == len(rs.ENTITY_FIELDS) for e in s['entities'])


def test_time_constants() -> None:
    assert sim.DRAW == 2
    assert MAX_TICKS == 6000


def test_get_state_is_a_fresh_snapshot() -> None:
    b = new_game(make_battle(), [HOG_EQ_DECK, HOG_EQ_DECK])
    s = get_state(b)
    s['players'][0]['hand'].clear()
    assert len(get_state(b)['players'][0]['hand']) == HAND_SIZE
    b.step([], 20)
    assert s['tick'] == 0 and get_state(b)['tick'] == 20
