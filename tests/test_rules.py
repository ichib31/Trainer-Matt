"""Simulator + env conformance with the project owner's rules summary.

Where the simulator behaves differently from the summary the test asserts what the simulator really
does and says so in a comment starting with "DIFFERS FROM SUMMARY".
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest
import royalesim as rs

from agent import tile_mask, tile_to_xy
from encode import encode
from env import RoyaleEnv
from sim import (CARD_NAMES, CATALOGUE, COLS, DRAW, HAND_SIZE, HOG_EQ_DECK, MAX_TICKS, NAME_TO_ID, OK,
                 ROWS, State, get_state, make_battle, new_game)

TICKS_PER_SECOND = 20
FULL_HP = [4824, 3052, 3052]  # king, princess, princess at level 11
KIND = rs.CATALOGUE_FIELDS.index('card_kind')
EARTHQUAKE = NAME_TO_ID['Earthquake']
# with shuffle=0 the hand is the first four cards: Earthquake sits in slot 1
EQ_SLOT1 = [NAME_TO_ID[n] for n in ['MightyMiner', 'Earthquake', 'Cannon', 'Firecracker', 'HogRider',
                                    'Skeletons', 'ElectroSpirit', 'Log']]
RED_KING = (162000, 522000)
RED_LEFT_PRINCESS = (63000, 459000)  # team 1, tower slot 1


def battle(start_tick: int = 0, elixir: tuple[int, int] = (5000, 5000),
           tower_hp: list[list[int]] | None = None, decks: list[list[int]] | None = None,
           shuffle: int = 0, seed: int = 0) -> rs.Battle:
    b = make_battle()
    b.reset(seed=seed, decks=decks or [HOG_EQ_DECK, HOG_EQ_DECK], shuffle=shuffle, start_tick=start_tick,
            elixir_milli=list(elixir), tower_hp=tower_hp, spawns=[])
    return b


def run_to_end(b: rs.Battle, limit: int = 7000, chunk: int = 4) -> State:
    s = get_state(b)
    while not s['game_over']:
        assert s['tick'] < limit, "game did not end"
        b.step([], chunk)
        s = get_state(b)
    return s


def elixir(b: rs.Battle, team: int = 0) -> int:
    return int(get_state(b)['players'][team]['elixir_milli'])


# -- time and elixir -----------------------------------------------------------------------

def test_clock_constants() -> None:
    s = get_state(battle())
    assert s['tick_ms'] * TICKS_PER_SECOND == 1000
    assert s['regular_ticks'] == 3 * 60 * TICKS_PER_SECOND == 3600
    assert s['overtime_ticks'] == 2 * 60 * TICKS_PER_SECOND == 2400
    assert MAX_TICKS == s['regular_ticks'] + s['overtime_ticks']


def test_start_with_five_elixir() -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK])
    assert [p['elixir_milli'] for p in get_state(b)['players']] == [5000, 5000]
    _, info = RoyaleEnv().reset(seed=0)
    assert info['elixir'] == 5.0


def test_elixir_caps_at_ten() -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK])
    b.step([], 400)
    assert elixir(b, 0) == elixir(b, 1) == 10000
    b.step([], 400)
    assert elixir(b, 0) == elixir(b, 1) == 10000


@pytest.mark.parametrize('start,rate,overtime', [
    (0, 1, False), (1200, 1, False),      # minutes 1-2: 1 elixir per 2.8 s
    (2400, 2, False), (3000, 2, False),   # minute 3: double elixir
    (3600, 2, True), (4200, 2, True),     # first overtime minute: double
    (4800, 3, True), (5400, 3, True),     # last overtime minute: triple
])
def test_elixir_rate_by_phase(start: int, rate: int, overtime: bool) -> None:
    b = battle(start_tick=start, elixir=(0, 0))
    s = get_state(b)
    assert s['elixir_rate'] == rate and s['overtime'] == overtime
    # one elixir per 56 ticks (2.8 s) at x1, so k elixir after ceil(k * 56 / rate) ticks
    done = 0
    for k in range(1, 6):
        need = -(-k * 56 // rate)
        b.step([], need - 1 - done)
        assert elixir(b, 0) < k * 1000, (k, need)
        b.step([], 1)
        done = need
        assert elixir(b, 0) >= k * 1000 and elixir(b, 1) == elixir(b, 0)


def test_elixir_rate_switches_at_the_right_ticks() -> None:
    b = battle(elixir=(0, 0))
    seen: dict[int, int] = {}
    for _ in range(MAX_TICKS // 40):
        b.step([], 40)
        s = get_state(b)
        seen.setdefault(s['elixir_rate'], s['tick'])
    assert seen == {1: 40, 2: 2400, 3: 4800}


# -- match length, overtime, tiebreak ------------------------------------------------------

def test_regulation_ends_at_3600_when_crowns_differ() -> None:
    b = battle(tower_hp=[FULL_HP, [4824, 0, 3052]])  # red starts a princess down: 1-0 in crowns
    assert [p['crowns'] for p in get_state(b)['players']] == [1, 0]
    b.step([], 3599)
    assert not get_state(b)['game_over']
    b.step([], 1)
    s = get_state(b)
    assert s['game_over'] and s['tick'] == 3600 and s['winner'] == 0 and not s['overtime']


def test_overtime_only_when_crowns_tied() -> None:
    b = battle(start_tick=3500)
    b.step([], 100)
    s = get_state(b)
    assert s['tick'] == 3600 and s['overtime'] and not s['game_over']


def test_identical_towers_after_overtime_is_a_draw() -> None:
    b = battle(start_tick=5900)
    s = run_to_end(b)
    assert s['winner'] == DRAW
    assert [p['crowns'] for p in s['players']] == [0, 0]
    # DIFFERS FROM SUMMARY (timing only): the match does not stop at 5:00 (tick 6000). The tiebreak
    # runs on after overtime and the draw is declared at tick 6148, so a full game is longer than
    # sim.MAX_TICKS and encode's time feature (tick / MAX_TICKS) slightly exceeds 1.
    assert s['tick'] == 6148 > MAX_TICKS


@pytest.mark.parametrize('red,blue,winner', [
    ([4824, 3052, 3051], FULL_HP, 0),             # red's weakest tower is 1 hp lower
    (FULL_HP, [4824, 3000, 3052], 1),
    ([4824, 3052, 3051], [4000, 3052, 3052], 0),  # the weakest single tower decides, not the king
])
def test_tiebreak_lowest_tower_loses(red: list[int], blue: list[int], winner: int) -> None:
    b = battle(start_tick=5900, tower_hp=[blue, red])
    s = run_to_end(b)
    assert s['winner'] == winner
    crowns = [p['crowns'] for p in s['players']]
    assert crowns[winner] == 1 and crowns[1 - winner] == 0
    # tiebreak: every tower drains until the weakest one falls, a little after tick 6000
    assert MAX_TICKS < s['tick'] <= 6200
    assert min(s['players'][1 - winner]['tower_hp']) == 0


def test_king_tower_down_ends_the_match_with_three_crowns() -> None:
    b = battle(start_tick=100, tower_hp=[FULL_HP, [30, 3052, 3052]], decks=[EQ_SLOT1, EQ_SLOT1])
    (card, reason, *_), = b.step([(0, 1, *RED_KING)], 0)
    assert card == EARTHQUAKE and reason == OK
    s = run_to_end(b, limit=400, chunk=1)
    assert s['tick'] < 200  # immediately, not at the end of regulation
    assert s['winner'] == 0 and s['players'][1]['tower_hp'][0] == 0
    assert [p['crowns'] for p in s['players']] == [3, 0]
    assert s['players'][1]['tower_hp'][1:] == [3052, 3052]  # princesses still stood: 3 crowns anyway
    after = s['tick']
    b.step([], 50)
    assert get_state(b)['tick'] == after  # a finished match does not run on


def test_three_crowns_through_the_env() -> None:
    """The unopposed push from TEAM_NOTES: both princesses' side falls, then the king; game over at 3-0."""
    env = RoyaleEnv(deck=EQ_SLOT1, shuffle=0)
    env.reset(seed=0)
    while True:
        cards, tiles = env.action_masks()
        tile = 11 * COLS + 9
        _, _, terminated, _, info = env.step((0, tile) if cards[0] and tiles[0, tile] else None)
        if terminated:
            break
    assert info['crowns'] == (3, 0) and info['winner'] == 0 and info['tick'] < 3600


# -- deck, hand and cycle ------------------------------------------------------------------

@pytest.mark.parametrize('shuffle', [0, 1, 2])
def test_hand_is_four_distinct_cards_plus_one_next(shuffle: int) -> None:
    for seed in range(8):
        s = get_state(battle(shuffle=shuffle, seed=seed))
        for p in s['players']:
            assert sorted(p['deck']) == sorted(HOG_EQ_DECK) and len(p['deck']) == 8
            assert len(p['hand']) == HAND_SIZE == len(set(p['hand']))
            assert p['next_card'] not in p['hand'] and set(p['hand']) | {p['next_card']} <= set(HOG_EQ_DECK)
            obs = encode(p['team'], s)
            assert obs[3].tolist() == [c + 1 for c in p['hand']] and obs[4] == p['next_card'] + 1


def test_unshuffled_start_takes_the_deck_in_order() -> None:
    p = get_state(battle(shuffle=0))['players'][0]
    assert p['hand'] == HOG_EQ_DECK[:4] and p['next_card'] == HOG_EQ_DECK[4]


def test_simulator_does_not_enforce_an_eight_card_deck() -> None:
    # DIFFERS FROM SUMMARY: the summary says an 8-card deck with 4 distinct cards in hand, but the
    # simulator accepts any deck: fewer or more than 8 cards and duplicates. RoyaleEnv rejects such decks.
    s = get_state(battle(decks=[HOG_EQ_DECK[:4], HOG_EQ_DECK]))
    assert s['players'][0]['next_card'] == -1  # 4 cards: nothing to show as "next"
    s = get_state(battle(decks=[HOG_EQ_DECK + [NAME_TO_ID['Knight']], HOG_EQ_DECK]))
    assert len(s['players'][0]['deck']) == 9
    s = get_state(battle(decks=[[HOG_EQ_DECK[0]] * 8, HOG_EQ_DECK]))
    assert len(set(s['players'][0]['hand'])) == 1  # four copies of one card in hand
    with pytest.raises(ValueError):
        RoyaleEnv(deck=[HOG_EQ_DECK[0]] * 8)


def legal_spot(b: rs.Battle, team: int, slot: int) -> tuple[int, int]:
    """Simulator coordinates of a tile where this hand slot may be played."""
    tiles = np.flatnonzero(tile_mask(b, team, slot))
    assert len(tiles), "no legal tile"
    return tile_to_xy(int(tiles[len(tiles) // 2]), team)


def test_card_cycle_is_a_fixed_queue() -> None:
    b = battle(start_tick=100, elixir=(10000, 10000))
    queue = list(HOG_EQ_DECK)  # hand = queue[:4] in slot order, next = queue[4], waiting = queue[4:]
    hand, waiting = queue[:4], queue[4:]
    for slot in [0, 2, 2, 1, 3, 0, 0, 1, 2, 3, 3, 0]:
        p = get_state(b)['players'][0]
        assert p['hand'] == hand and p['next_card'] == waiting[0]
        played = hand[slot]
        (card, reason, *_), = b.step([(0, slot, *legal_spot(b, 0, slot))], 0)
        assert reason == OK and card == played
        hand[slot] = waiting.pop(0)
        waiting.append(played)
        b.step([], 240)  # enough time to afford a 4-elixir card again
    p = get_state(b)['players'][0]
    assert p['hand'] == hand and p['next_card'] == waiting[0]


def test_played_card_returns_after_four_other_plays() -> None:
    b = battle(start_tick=100, elixir=(10000, 10000))
    first = get_state(b)['players'][0]['hand'][0]
    b.step([(0, 0, *legal_spot(b, 0, 0))], 0)
    for k in range(1, 5):
        p = get_state(b)['players'][0]
        assert first not in p['hand']
        assert (p['next_card'] == first) == (k == 4)  # visible as "next" just before it returns
        b.step([], 240)
        b.step([(0, 1, *legal_spot(b, 0, 1))], 0)
    assert get_state(b)['players'][0]['hand'][1] == first


# -- towers --------------------------------------------------------------------------------

def test_level_11_tower_hitpoints() -> None:
    b = battle()
    assert b.tower_level() == 11
    s = get_state(b)
    for p in s['players']:
        assert p['tower_hp'] == p['tower_max_hp'] == FULL_HP
    kinds = {2: 4824, 3: 3052}  # entity kind 2 = king tower, 3 = princess tower
    towers = [e for e in s['entities'] if e[rs.ENTITY_FIELDS.index('kind')] in kinds]
    assert len(towers) == 6
    for e in towers:
        assert e[rs.ENTITY_FIELDS.index('hp')] == kinds[e[rs.ENTITY_FIELDS.index('kind')]]


def king_active(b: rs.Battle, team: int = 1) -> bool:
    return bool(get_state(b)['players'][team]['king_active'])


def test_king_tower_sleeps_while_untouched() -> None:
    b = battle()
    for _ in range(10):
        b.step([], 100)
        assert not king_active(b, 0) and not king_active(b, 1)


def test_king_tower_activates_when_damaged() -> None:
    b = battle(start_tick=100, decks=[EQ_SLOT1, EQ_SLOT1])
    b.step([(0, 1, *RED_KING)], 0)  # Earthquake on the red king
    hit = None
    for _ in range(200):
        b.step([], 1)
        s = get_state(b)
        if hit is None and s['players'][1]['tower_hp'][0] < 4824:
            hit = s['tick']
        if king_active(b):
            break
    assert hit is not None and king_active(b)
    # DIFFERS FROM SUMMARY (timing only): activation is not instant; the king wakes 71 ticks (3.55 s)
    # after the trigger (a wake-up delay, `king_wake_ms`).
    assert get_state(b)['tick'] - hit == 71
    assert not king_active(b, 0)


def test_king_tower_activates_when_a_princess_dies() -> None:
    b = battle(start_tick=100, tower_hp=[FULL_HP, [4824, 50, 3052]], decks=[EQ_SLOT1, EQ_SLOT1])
    b.step([(0, 1, *RED_LEFT_PRINCESS)], 0)
    fell = None
    for _ in range(300):
        b.step([], 1)
        s = get_state(b)
        if fell is None and s['players'][1]['tower_hp'][1] == 0:
            fell = s['tick']
            assert s['players'][0]['crowns'] == 1
        if king_active(b):
            break
    assert fell is not None and king_active(b)
    assert get_state(b)['players'][1]['tower_hp'][0] == 4824  # the king itself was never hit
    assert get_state(b)['tick'] - fell == 71  # same 3.55 s wake-up delay as above


# -- deploy territory ----------------------------------------------------------------------

@pytest.mark.parametrize('team', [0, 1])
def test_deploy_territory_at_the_start(team: int) -> None:
    seen = {}
    for order in (HOG_EQ_DECK, HOG_EQ_DECK[4:] + HOG_EQ_DECK[:4]):
        b = battle(start_tick=100, elixir=(10000, 10000), decks=[order, order])
        for slot, card in enumerate(get_state(b)['players'][team]['hand']):
            m = tile_mask(b, team, slot).reshape(ROWS, COLS)  # own view: rows 0-15 are our half
            name, kind = CARD_NAMES[card], CATALOGUE[card][KIND]
            seen[name] = kind
            assert m[:ROWS // 2].any(), name
            if kind == 'SPELL' and name != 'Log':
                assert m.all(), name  # spells: anywhere, enemy half and river included
            else:
                assert not m[ROWS // 2:].any(), name  # troops, buildings and The Log: own half only
    assert len(seen) == 8
    assert seen['Log'] == 'SPELL' and seen['Earthquake'] == 'SPELL' and seen['HogRider'] == 'TROOP'


def test_cards_are_too_early_before_tick_90() -> None:
    # Not in the summary (an extra simulator rule): no card can be played before tick 90 (4.5 s).
    for t in (0, 50, 89):
        assert rs.DEPLOY_REASONS[battle(start_tick=t).check_deploy(0, 1, *RED_KING)] == 'TOO_EARLY'
    assert battle(start_tick=90).check_deploy(0, 1, *RED_KING) == OK
    b = battle()
    b.step([], 90)
    assert b.check_deploy(0, 1, *RED_KING) == OK


# -- hidden information --------------------------------------------------------------------

def assert_same_obs(a: Any, b: Any) -> None:
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


@pytest.mark.parametrize('team', [0, 1])
def test_observation_ignores_opponent_elixir_and_hand(team: int) -> None:
    # the two battles differ only in the opponent's elixir and card order (so its hand and next card)
    other_elixir, other_deck = [5000, 5000], [HOG_EQ_DECK, HOG_EQ_DECK]
    other_elixir[1 - team], other_deck[1 - team] = 9000, HOG_EQ_DECK[::-1]
    a = battle()
    b = battle(elixir=(other_elixir[0], other_elixir[1]), decks=other_deck)
    for _ in range(3):
        sa, sb = get_state(a), get_state(b)
        op = 1 - team
        assert sa['players'][op]['elixir_milli'] != sb['players'][op]['elixir_milli']
        assert sa['players'][op]['hand'] != sb['players'][op]['hand']
        assert_same_obs(encode(team, sa), encode(team, sb))
        assert not np.array_equal(encode(op, sa)[3], encode(op, sb)[3])  # the opponent's own view differs
        a.step([], 30)
        b.step([], 30)


def test_observation_ignores_every_private_opponent_field() -> None:
    env = RoyaleEnv()
    env.reset(seed=3)
    for _ in range(20):
        env.step(None)
    assert env.state is not None
    s = env.state
    t = copy.deepcopy(s)
    op = t['players'][1]
    op['elixir_milli'] = 123
    op['hand'] = [c for c in HOG_EQ_DECK if c not in op['hand']]
    op['hand_costs'] = [9, 9, 9, 9]
    op['next_card'] = -1
    op['deck'] = list(reversed(op['deck']))
    assert_same_obs(encode(0, s), encode(0, t))


def test_env_observation_ignores_opponent_deck_order() -> None:
    a, b = RoyaleEnv(shuffle=0), RoyaleEnv(shuffle=0, opp_deck=HOG_EQ_DECK[::-1])
    oa, _ = a.reset(seed=0)
    ob, _ = b.reset(seed=0)
    assert_same_obs(oa, ob)
    for _ in range(12):
        oa, *_ = a.step(None)
        ob, *_ = b.step(None)
        assert_same_obs(oa, ob)
