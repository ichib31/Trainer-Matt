"""Replay converter: card names, deck-order inference, and rebuilding states from a replay."""
from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import pytest

import converter
from agent import tile_to_xy, xy_to_tile
from converter import (EXCEPTIONS, PLAY_DELAY, Samples, card_map, convert, event_xy, hog_sides,
                       infer_deck_order, replay_game, tower_map)
from peek import HOG_EQ, base_key, is_hog_deck
from sim import (ABILITY, ARENA_H, ARENA_W, CARD_NAMES, HAND_SIZE, HOG_EQ_DECK, HOG_EQ_NAMES,
                 NAME_TO_ID, NOOP, OK, T, UNIT_TYPES, get_state, make_battle, new_game)

HOG_KEYS = ["hog-rider", "earthquake", "cannon", "firecracker",
            "mighty-miner", "skeletons", "electro-spirit", "the-log"]
REPLAYS = "hog_eq_replays.parquet"


# -- card and tower names ----------------------------------------------------------------------

def test_card_map_plain_names() -> None:
    assert card_map("hog-rider") == (NAME_TO_ID["HogRider"], 0)
    assert card_map("mini-pekka") == (NAME_TO_ID["MiniPekka"], 0)


def test_card_map_forms() -> None:
    assert card_map("cannon-ev1") == (NAME_TO_ID["Cannon"], 1)
    assert card_map("knight-hero") == (NAME_TO_ID["Knight"], 2)


def test_card_map_exceptions_all_resolve() -> None:
    for key, name in EXCEPTIONS.items():
        assert card_map(key) == (NAME_TO_ID[name], 0)
        assert card_map(key + "-ev1") == (NAME_TO_ID[name], 1)


def test_card_map_hog_deck_matches_sim_deck() -> None:
    assert [card_map(k)[0] for k in HOG_KEYS] == HOG_EQ_DECK
    assert {base_key(k) for k in HOG_KEYS} == HOG_EQ


def test_card_map_unknown_card_names_the_key() -> None:
    with pytest.raises(KeyError, match="not-a-card"):
        card_map("not-a-card")


def test_tower_map() -> None:
    assert tower_map({"card_key": "tower-princess", "level": 16}) == ("PrincessTower", 16)
    assert tower_map({"card_key": "royal-chef", "level": "14"}) == ("ChefTower", 14)
    with pytest.raises(KeyError):
        tower_map({"card_key": "nope", "level": 1})


def test_is_hog_deck() -> None:
    assert is_hog_deck(HOG_KEYS)
    assert is_hog_deck(["hog-rider-ev1", "earthquake", "cannon-ev1", "firecracker", "skeletons",
                        "ice-spirit", "the-log", "knight"])           # 6 of the 8
    assert not is_hog_deck(["hog-rider", "fireball", "cannon", "firecracker", "mighty-miner",
                            "skeletons", "electro-spirit", "the-log"])  # no Earthquake


# -- coordinates -------------------------------------------------------------------------------

def _event(side: str, tick: int, card: str, x: int, y: int, index: int = 0) -> dict[str, Any]:
    """A replay play at simulator point (x, y)."""
    scale = T // converter.REPLAY_UNITS_PER_TILE
    return {"source_index": index, "replay_tick_20hz": tick, "side": side, "kind": "play_card",
            "card_key": card,
            "coordinates": {"native_world_units": {"x": x // scale, "y": y // scale}}}


def test_event_xy_scales_and_clamps() -> None:
    assert event_xy(_event("team", 0, "cannon", 171000, 207000)) == (171000, 207000)
    edge = {"coordinates": {"native_world_units": {"x": 18000, "y": 32000}}}
    assert event_xy(edge) == (ARENA_W - 1, ARENA_H - 1)


def test_event_xy_lands_in_same_tile_for_both_views() -> None:
    x, y = event_xy(_event("team", 0, "cannon", 171000, 207000))
    for team in (0, 1):
        assert tile_to_xy(xy_to_tile(x, y, team), team) == (171000, 207000)


# -- deck order --------------------------------------------------------------------------------

def _simulate_plays(deck: list[int], n: int, rng: random.Random) -> list[int]:
    """Cards played in a game dealt from `deck` unshuffled, choosing hand slots at random."""
    hand, queue, plays = deck[:HAND_SIZE], deck[HAND_SIZE:], []
    for _ in range(n):
        k = rng.randrange(HAND_SIZE)
        plays.append(hand[k])
        queue.append(hand[k])
        hand[k] = queue.pop(0)
    return plays


def _dealable(order: list[int], plays: list[int]) -> bool:
    hand, queue = order[:HAND_SIZE], order[HAND_SIZE:]
    for card in plays:
        if card not in hand:
            return False
        k = hand.index(card)
        queue.append(card)
        hand[k] = queue.pop(0)
    return True


def test_infer_deck_order_explains_random_games() -> None:
    rng = random.Random(0)
    for _ in range(200):
        deck = rng.sample(range(100), 8)
        plays = _simulate_plays(deck.copy(), rng.randrange(0, 60), rng)
        order, explained = infer_deck_order(sorted(deck), plays)
        assert sorted(order) == sorted(deck)
        assert explained == len(plays)
        assert _dealable(order, plays)


def test_infer_deck_order_places_known_cards() -> None:
    deck = [10, 11, 12, 13, 14, 15, 16, 17]
    plays = [10, 14, 15, 16, 17, 10]
    order, explained = infer_deck_order(sorted(deck, reverse=True), plays)
    assert explained == len(plays) and _dealable(order, plays)
    assert 10 in order[:HAND_SIZE]          # the first card played was in the opening hand
    # at most four cards can be played before the first draw is needed
    order, explained = infer_deck_order(deck, [10, 11, 12, 13, 14])
    assert explained == 5 and _dealable(order, [10, 11, 12, 13, 14])


def test_infer_deck_order_no_plays_keeps_deck() -> None:
    assert infer_deck_order([3, 1, 2, 0, 7, 6, 5, 4], []) == ([3, 1, 2, 0, 7, 6, 5, 4], 0)


def test_infer_deck_order_impossible_sequence_is_best_effort() -> None:
    deck = list(range(8))
    # the same card twice in a row can never be dealt: only the first play is explained
    order, explained = infer_deck_order(deck, [0, 0, 1])
    assert sorted(order) == deck
    assert explained == 1


def test_infer_deck_order_matches_simulator_dealing() -> None:
    """Cards played in a real simulator game are explained, and the order deals the same hands."""
    rng = random.Random(1)
    b = make_battle()
    x, y = tile_to_xy(11 * 18 + 9, 0)
    for _ in range(5):
        deck = rng.sample(HOG_EQ_DECK, 8)
        new_game(b, [deck, deck], shuffle=0)
        b.step([], 100)
        plays: list[int] = []
        for _ in range(400):                      # bounded: stop after 12 plays or 400 tries
            if len(plays) == 12 or get_state(b)['game_over']:
                break
            slot = rng.randrange(HAND_SIZE)
            if b.check_deploy(0, slot, x, y) == OK:
                plays.append(get_state(b)['players'][0]['hand'][slot])
                b.step([(0, slot, x, y)], 1)
            else:
                b.step([], 10)
        assert len(plays) >= 8
        order, explained = infer_deck_order(sorted(deck), plays)
        assert explained == len(plays) and _dealable(order, plays)


# -- replaying a game --------------------------------------------------------------------------

def _payload(events: list[dict[str, Any]], result: str = "victory",
             opp_deck: list[str] | None = None) -> dict[str, Any]:
    def player(keys: list[str]) -> dict[str, Any]:
        return {"players": [{"deck": [{"card_key": k, "level": 11} for k in keys],
                             "tower_card": {"card_key": "tower-princess", "level": 11}}]}
    return {"battle": {"team": player(HOG_KEYS), "opponent": player(opp_deck or HOG_KEYS),
                       "result": result},
            "events": events}


STEP = 170  # ticks between scripted plays: slow enough to afford the whole deck in turn


def _scripted_events(n: int = 8) -> list[dict[str, Any]]:
    """Both sides play their deck in order (a card is back in hand eight plays later)."""
    events = []
    for i in range(n):
        tick = 200 + STEP * i
        events.append(_event("team", tick, HOG_KEYS[i % 8], 171000, 207000, 2 * i))
        events.append(_event("opponent", tick + 40, HOG_KEYS[i % 8], 153000, 369000, 2 * i + 1))
    return events


def test_replay_game_accepts_scripted_moves() -> None:
    res = replay_game(_payload(_scripted_events()), noop_every=0)
    assert res.outcomes == {"OK": 16}
    assert res.accepted == 1.0 and not res.ended_early
    assert len(res.samples) == 16


def test_replay_rows_are_the_state_at_the_tap() -> None:
    events = _scripted_events(2)
    res = replay_game(_payload(events), ["team"], noop_every=0)
    data = res.samples.arrays()
    assert len(res.samples) == 2
    # glob[1] is tick / 6000: the row is taken when the card was tapped, not when it landed
    assert data['glob'][0, 1] == pytest.approx(200 / 6000)
    assert data['glob'][1, 1] == pytest.approx((200 + STEP) / 6000)
    for row, e in enumerate(e for e in events if e["side"] == "team"):
        card = card_map(e["card_key"])[0]
        assert data['hand_ids'][row, data['slot'][row]] == card + 1
        assert data['tile'][row] == xy_to_tile(171000, 207000, 0)
        assert data['card_mask'][row, data['slot'][row]]


def test_replay_moves_land_after_the_play_delay() -> None:
    b = make_battle()
    replay_game(_payload([_event("team", 300, "skeletons", 171000, 207000)]), [], b, noop_every=0)
    assert get_state(b)['tick'] == 300 + PLAY_DELAY
    replay_game(_payload([_event("team", 300, "skeletons", 171000, 207000)]), [], b, noop_every=0,
                play_delay=0)
    assert get_state(b)['tick'] == 300


def test_replay_opponent_rows_use_own_view() -> None:
    res = replay_game(_payload(_scripted_events(1)), ["opponent"], noop_every=0)
    data = res.samples.arrays()
    # (153000, 369000) is column 8, row 20 for team 0; rotated for team 1 it is column 9, row 11
    assert data['tile'].tolist() == [11 * 18 + 9]


def test_replay_learn_sides_selects_rows() -> None:
    payload = _payload(_scripted_events())
    assert len(replay_game(payload, [], noop_every=0).samples) == 0
    assert len(replay_game(payload, ["team"], noop_every=0).samples) == 8
    assert len(replay_game(payload, ["team", "opponent"], noop_every=0).samples) == 16


def test_replay_wait_rows() -> None:
    res = replay_game(_payload(_scripted_events(3)), ["team"], noop_every=20)
    data = res.samples.arrays()
    waits = data['slot'] == NOOP
    assert waits.sum() > 0 and (data['slot'] < HAND_SIZE).sum() == 3
    assert (data['tile'][waits] == -1).all()
    ticks = np.rint(data['glob'][:, 1] * 6000).astype(int)
    assert (ticks[waits] % 20 == 0).all()
    # a wait row always had some real alternative, and never sits right before a tap
    assert (data['card_mask'][waits, :HAND_SIZE].any(axis=1) | data['card_mask'][waits, ABILITY]).all()
    for tap in (200, 200 + STEP, 200 + 2 * STEP):
        assert not ((ticks[waits] <= tap) & (tap < ticks[waits] + 20)).any()


def test_replay_reports_moves_it_cannot_make() -> None:
    events = [
        _event("team", 200, "skeletons", 171000, 207000, 0),
        _event("team", 260, "skeletons", 171000, 207000, 1),   # just played: not in hand
        _event("team", 400, "cannon", 171000, 477000, 2),      # enemy half
    ]
    res = replay_game(_payload(events), ["team"], noop_every=0)
    assert res.outcomes["OK"] == 1
    assert res.outcomes["NOT_IN_HAND"] == 1
    assert sum(res.outcomes.values()) == 3 and res.accepted == pytest.approx(1 / 3)
    assert len(res.samples) == 1


def test_replay_waits_briefly_for_elixir() -> None:
    # two 4-elixir cards back to back: the second is a little short at its recorded tick
    events = [_event("team", 100, "hog-rider", 171000, 207000, 0),
              _event("team", 110, "mighty-miner", 171000, 207000, 1)]
    assert replay_game(_payload(events), [], noop_every=0, max_wait=0).outcomes["NOT_ENOUGH_ELIXIR"] == 1
    assert replay_game(_payload(events), [], noop_every=0, max_wait=200).outcomes == {"OK": 2}


def test_replay_ability() -> None:
    events = [_event("team", 200, "mighty-miner", 171000, 207000, 0),
              {"source_index": 1, "replay_tick_20hz": 320, "side": "team", "kind": "activate_ability"},
              {"source_index": 2, "replay_tick_20hz": 330, "side": "opponent", "kind": "activate_ability"}]
    res = replay_game(_payload(events), ["team"], noop_every=0)
    assert res.outcomes == {"OK": 2, "ABILITY_REFUSED": 1}
    assert res.samples.slot == [res.samples.slot[0], ABILITY]
    assert res.samples.tile[1] == -1


def test_replay_expected_winner_and_unknown_cards() -> None:
    assert replay_game(_payload([], "victory"), [], noop_every=0).expected_winner == 0
    assert replay_game(_payload([], "defeat"), [], noop_every=0).expected_winner == 1
    with pytest.raises(KeyError):
        replay_game(_payload([], opp_deck=["not-a-card"] * 8))


def test_replay_unsupported_form_falls_back_to_plain_card() -> None:
    deck = ["mirror-ev1"] + HOG_KEYS[1:]
    res = replay_game(_payload([_event("opponent", 300, "skeletons", 153000, 369000)], opp_deck=deck),
                      [], noop_every=0)
    assert res.outcomes == {"OK": 1}


def test_replay_is_deterministic() -> None:
    a = replay_game(_payload(_scripted_events())).samples.arrays()
    b = replay_game(_payload(_scripted_events())).samples.arrays()
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key])


def test_hog_sides() -> None:
    assert hog_sides(_payload([])) == ["team", "opponent"]
    other = ["knight", "archers", "fireball", "giant", "musketeer", "zap", "minions", "goblins"]
    assert hog_sides(_payload([], opp_deck=other)) == ["team"]


# -- dataset layout ----------------------------------------------------------------------------

def test_samples_arrays_layout() -> None:
    data = replay_game(_payload(_scripted_events()), game=7).samples.arrays()
    n = len(data['slot'])
    assert n > 16
    shapes = {'glob': (n, 9), 'units': (n, 64, 5), 'unit_ids': (n, 64), 'hand_ids': (n, 4),
              'next_id': (n,), 'card_mask': (n, 6), 'slot': (n,), 'tile': (n,), 'game': (n,)}
    assert {k: v.shape for k, v in data.items()} == shapes
    assert (data['game'] == 7).all()
    assert data['card_mask'][:, NOOP].all()
    cards = data['slot'] < HAND_SIZE
    assert ((data['tile'][cards] >= 0) & (data['tile'][cards] < 576)).all()
    assert (data['tile'][~cards] == -1).all()
    assert data['unit_ids'].max() <= len(UNIT_TYPES)
    assert data['hand_ids'].max() <= len(CARD_NAMES)


def test_empty_samples_arrays_keep_their_shapes() -> None:
    data = Samples().arrays()
    assert data['glob'].shape == (0, 9) and data['units'].shape == (0, 64, 5)
    assert data['card_mask'].shape == (0, 6)


def test_convert_writes_npz(tmp_path: Any) -> None:
    import json
    import pandas as pd

    good = _payload(_scripted_events())
    bad_moves = _payload([_event("team", 200 + 30 * i, "skeletons", 171000, 207000, i)
                          for i in range(6)])                       # mostly NOT_IN_HAND
    broken = _payload([], opp_deck=["not-a-card"] * 8)
    src = tmp_path / "replays.parquet"
    pd.DataFrame({"payload_json": [json.dumps(p) for p in (good, bad_moves, broken)]}).to_parquet(src)
    out = tmp_path / "data.npz"
    summary = convert(str(src), str(out))
    assert summary['games'] == 3 and summary['kept'] == 1 and summary['failed'] == 1
    data = np.load(out)
    assert len(data['slot']) == summary['rows'] > 0
    assert summary['card_rows'] == 16
    assert summary['card_rows'] + summary['wait_rows'] + summary['ability_rows'] == summary['rows']
    assert set(np.unique(data['game'])) == {0}
    assert convert(str(src), str(out), limit=1)['games'] == 1


@pytest.mark.skipif(not os.path.exists(REPLAYS), reason="real replay file not downloaded")
def test_real_replays_mostly_reproduce() -> None:
    import json
    import pandas as pd

    payloads = pd.read_parquet(REPLAYS, columns=["payload_json"])["payload_json"][:25]
    b = make_battle()
    accepted, rows = [], 0
    for text in payloads:
        payload = json.loads(text)
        sides = hog_sides(payload)
        assert sides
        res = replay_game(payload, sides, b)
        accepted.append(res.accepted)
        rows += len(res.samples)
    assert np.median(accepted) >= 0.9
    assert rows > 1000


# -- fidelity fixes ----------------------------------------------------------------------------

def test_defaults_match_the_measured_settings() -> None:
    assert PLAY_DELAY == 0 and converter.MAX_WAIT == 60


def test_move_short_of_elixir_is_learned_from_when_it_becomes_affordable() -> None:
    events = [_event("team", 100, "hog-rider", 171000, 207000, 0),
              _event("team", 110, "mighty-miner", 171000, 207000, 1)]
    res = replay_game(_payload(events), ["team"], noop_every=0)
    assert res.outcomes == {"OK": 2}
    data = res.samples.arrays()
    assert len(data['slot']) == 2
    # the second row is taken later than its recorded tick, with the card affordable
    assert data['glob'][1, 1] > 110 / 6000
    assert data['card_mask'][1, data['slot'][1]]
    assert data['hand_ids'][1, data['slot'][1]] == NAME_TO_ID["MightyMiner"] + 1


def test_start_elixir_is_passed_to_the_simulator() -> None:
    events = [_event("team", 100, "hog-rider", 171000, 207000, 0),
              _event("team", 110, "mighty-miner", 171000, 207000, 1)]
    short = replay_game(_payload(events), [], noop_every=0, max_wait=0)
    assert short.outcomes["NOT_ENOUGH_ELIXIR"] == 1
    assert replay_game(_payload(events), [], noop_every=0, max_wait=0,
                       start_elixir=7000).outcomes == {"OK": 2}


def test_refused_tile_is_moved_to_a_neighbour() -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], shuffle=0)
    b.step([], 300)
    # a troop one tile over the river line is refused there but legal on its own side
    slot = 0
    refused = next((x, y) for y in range(15 * T + T // 2, 18 * T, T) for x in [171000]
                   if b.check_deploy(0, slot, x, y) != OK)
    near = converter._nearby_legal(b, 0, slot, *refused)
    assert near is not None and b.check_deploy(0, slot, *near) == OK
    assert abs(near[0] - refused[0]) <= 2 * T and abs(near[1] - refused[1]) <= 2 * T
    # nothing legal within reach deep in enemy territory
    assert converter._nearby_legal(b, 0, slot, 171000, 28 * T + T // 2) is None


def test_relocated_moves_are_counted_and_labelled_with_the_landing_tile() -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], shuffle=0)
    b.step([], 300)
    x, y = next((171000, yy) for yy in range(15 * T + T // 2, 18 * T, T)
                if b.check_deploy(0, 0, 171000, yy) != OK)
    res = replay_game(_payload([_event("team", 300, "hog-rider", x, y)]), ["team"], noop_every=0)
    assert res.outcomes == {"OK": 1} and res.relocated == 1
    tile = int(res.samples.tile[0])
    assert tile != xy_to_tile(x, y, 0)
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], shuffle=0)
    b.step([], 300)
    assert b.check_deploy(0, 0, *tile_to_xy(tile, 0)) == OK


def _with_end(payload: dict[str, Any], seconds: float, team_hp: tuple[int, int, int],
              opp_hp: tuple[int, int, int]) -> dict[str, Any]:
    payload["replay"] = {"duration": {"timeline_seconds": seconds}}
    for side, (king, p0, p1) in (("team", team_hp), ("opponent", opp_hp)):
        payload["battle"][side]["players"][0]["source_final_tower_hp"] = {
            "king": king, "princess0": p0, "princess1": p1, "total": king + p0 + p1}
    return payload


def test_tower_error_is_zero_for_an_untouched_game() -> None:
    full = (4824, 3052, 3052)
    b = make_battle()
    res = replay_game(_with_end(_payload([]), 100.0, full, full), [], b, noop_every=0)
    assert res.tower_error == pytest.approx(0.0)
    # the simulator ran on to the real end: the marker minus its lag
    assert get_state(b)['tick'] == 2000 - converter.END_MARKER_LAG


def test_tower_error_measures_the_gap_and_ignores_princess_order() -> None:
    full = (4824, 3052, 3052)
    one_down = replay_game(_with_end(_payload([]), 100.0, full, (4824, 3052, 0)), [], noop_every=0)
    assert one_down.tower_error == pytest.approx(1 / 6)       # one of six towers fully wrong
    swapped = replay_game(_with_end(_payload([]), 100.0, full, (4824, 0, 3052)), [], noop_every=0)
    assert swapped.tower_error == pytest.approx(1 / 6)


def test_tower_error_is_none_without_recorded_health() -> None:
    assert replay_game(_payload([]), [], noop_every=0).tower_error is None


def test_uses_tower_troop() -> None:
    payload = _payload([])
    assert not converter.uses_tower_troop(payload)
    payload["battle"]["opponent"]["players"][0]["tower_card"]["card_key"] = "royal-chef"
    assert converter.uses_tower_troop(payload)


def test_convert_drops_tower_troop_games_unless_asked(tmp_path: Any) -> None:
    import json
    import pandas as pd

    chef = _payload(_scripted_events())
    chef["battle"]["team"]["players"][0]["tower_card"]["card_key"] = "royal-chef"
    src = tmp_path / "replays.parquet"
    pd.DataFrame({"payload_json": [json.dumps(p) for p in (_payload(_scripted_events()), chef)]}
                 ).to_parquet(src)
    out = tmp_path / "data.npz"
    dropped = convert(str(src), str(out))
    assert dropped['tower_troop_games'] == 1 and dropped['kept'] == 1
    kept = convert(str(src), str(out), keep_tower_troops=True)
    assert kept['tower_troop_games'] == 0 and kept['kept'] == 2
    assert kept['rows'] == 2 * dropped['rows']
