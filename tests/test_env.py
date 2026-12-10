"""RoyaleEnv, its opponents and towers_lost."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
import royalesim as rs
import torch

from agent import choose, tile_to_xy, xy_to_tile
from encode import F, MAX_UNITS, TOWER_KINDS, UNIT_DIM, Obs, encode
from env import Action, NoopOpponent, PolicyOpponent, RandomOpponent, RoyaleEnv, towers_lost
from model import Policy
from sim import (ABILITY, ABILITY_SLOT, ARENA_H, CATALOGUE, COLS, DEPLOY_REASONS, DRAW, HAND_SIZE,
                 HOG_EQ_DECK, N_CARDS, N_CHOICES, N_TILES, NAME_TO_ID, NOOP, OK, ROWS, Command, State,
                 get_state, make_battle, new_game)

KIND = rs.CATALOGUE_FIELDS.index('card_kind')
MM = NAME_TO_ID['MightyMiner']
MM_FIRST = [MM] + [c for c in HOG_EQ_DECK if c != MM]  # with shuffle=0 the Mighty Miner is in slot 0
# Deck order for an unopposed push that wins by three crowns in about 600 ticks (see TEAM_NOTES).
PUSH_DECK = [NAME_TO_ID[n] for n in ['MightyMiner', 'Earthquake', 'Cannon', 'Firecracker', 'HogRider',
                                     'Skeletons', 'ElectroSpirit', 'Log']]
PUSH_TILE = xy_to_tile(171000, 207000, 0)  # own-view tile on the right lane, valid for both teams
FIRST_PLAY_TICK = 100  # cards are TOO_EARLY before tick 90; decision_ticks=10 lands on 100


def hand(env: RoyaleEnv) -> list[int]:
    assert env.state is not None
    return list(env.state['players'][env.team]['hand'])


def elixir_milli(env: RoyaleEnv) -> int:
    assert env.state is not None
    return int(env.state['players'][env.team]['elixir_milli'])


def tick(env: RoyaleEnv) -> int:
    assert env.state is not None
    return int(env.state['tick'])


def wait_until(env: RoyaleEnv, t: int) -> None:
    while tick(env) < t:
        env.step(None)


def same_obs(a: Obs, b: Obs) -> bool:
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def random_action(env: RoyaleEnv, rng: np.random.Generator, p_play: float = 0.5) -> Action:
    """A legal (slot, tile) drawn from the masks with probability p_play, else a wait."""
    cards, tiles = env.action_masks()
    slots = np.flatnonzero(cards[:HAND_SIZE])
    if len(slots) == 0 or rng.random() >= p_play:
        return None
    slot = int(rng.choice(slots))
    return slot, int(rng.choice(np.flatnonzero(tiles[slot])))


def push_action(env: RoyaleEnv) -> Action:
    """Slot 0 on the push tile whenever the masks allow it (the unopposed-push script)."""
    cards, tiles = env.action_masks()
    return (0, PUSH_TILE) if cards[0] and tiles[0, PUSH_TILE] else None


def troop_slot(env: RoyaleEnv) -> int:
    kinds = [CATALOGUE[c][KIND] for c in hand(env)]
    return kinds.index('TROOP')


def play_out(env: RoyaleEnv, policy: Callable[[RoyaleEnv], Action]) -> tuple[float, list[float], dict[str, Any]]:
    """Run to the end of the episode; returns (total reward, rewards, last info)."""
    rewards: list[float] = []
    while True:
        _, r, terminated, truncated, info = env.step(policy(env))
        rewards.append(r)
        if terminated or truncated:
            return sum(rewards), rewards, info


# -- reset ---------------------------------------------------------------------------------

@pytest.mark.parametrize('team', [0, 1])
def test_reset_observation_shapes_and_dtypes(team: int) -> None:
    env = RoyaleEnv(team=team)
    obs, _ = env.reset(seed=0)
    glob, units, unit_ids, hand_ids, next_id = obs
    assert glob.shape == (9,) and glob.dtype == np.float32
    assert units.shape == (MAX_UNITS, UNIT_DIM) and units.dtype == np.float32
    assert unit_ids.shape == (MAX_UNITS,) and unit_ids.dtype == np.int64
    assert hand_ids.shape == (HAND_SIZE,) and hand_ids.dtype == np.int64
    assert isinstance(next_id, np.int64)
    # empty board at the start: no units, ids shifted by +1 so every hand card is non-zero
    assert not unit_ids.any() and not units.any()
    assert ((hand_ids >= 1) & (hand_ids <= N_CARDS)).all() and 1 <= next_id <= N_CARDS
    assert glob[0] == pytest.approx(0.5) and glob[1] == 0 and glob[2] == 0
    assert (glob[3:] == 1).all()


def test_reset_info() -> None:
    env = RoyaleEnv()
    _, info = env.reset(seed=3)
    assert set(info) == {'tick', 'winner', 'elixir', 'crowns', 'card_mask'}
    assert info['tick'] == 0 and info['winner'] == -1
    assert info['elixir'] == 5.0 and info['crowns'] == (0, 0)
    mask = info['card_mask']
    assert mask.shape == (N_CHOICES,) and mask.dtype == bool
    assert mask.tolist() == [False] * HAND_SIZE + [True, False]  # tick 0: only waiting is legal
    assert env.seed == 3 and not env.done


def test_reset_without_seed() -> None:
    env = RoyaleEnv(opponent=RandomOpponent())
    obs, info = env.reset()
    assert isinstance(env.seed, int) and 0 <= env.seed < 2**31
    assert info['tick'] == 0 and obs[3].shape == (HAND_SIZE,)
    env.step(None)
    assert tick(env) == env.decision_ticks


def test_reset_fully_clears_a_finished_episode() -> None:
    env = RoyaleEnv(deck=PUSH_DECK, shuffle=0)
    env.reset(seed=0)
    _, _, info = play_out(env, push_action)
    assert env.done and info['winner'] == 0 and info['crowns'] == (3, 0)

    obs, info = env.reset(seed=1)
    fresh = RoyaleEnv(deck=PUSH_DECK, shuffle=0)
    fresh_obs, fresh_info = fresh.reset(seed=1)
    assert not env.done
    assert env.b.state_hash() == fresh.b.state_hash()
    assert same_obs(obs, fresh_obs)
    assert info['tick'] == 0 and info['winner'] == -1 and info['crowns'] == (0, 0)
    assert np.array_equal(info['card_mask'], fresh_info['card_mask'])
    assert env.state is not None
    for p in env.state['players']:
        assert p['tower_hp'] == p['tower_max_hp'] and p['elixir_milli'] == 5000
    assert fresh.state is not None and env.state['entities'] == fresh.state['entities']
    env.step(None)  # usable again
    assert tick(env) == env.decision_ticks


# -- errors --------------------------------------------------------------------------------

def test_step_before_reset_raises() -> None:
    env = RoyaleEnv()
    with pytest.raises(RuntimeError):
        env.step(None)
    with pytest.raises(RuntimeError):
        env.action_masks()


def test_step_after_termination_raises() -> None:
    env = RoyaleEnv(deck=PUSH_DECK, shuffle=0)
    env.reset(seed=0)
    play_out(env, push_action)
    with pytest.raises(RuntimeError):
        env.step(None)


def test_step_after_truncation_raises() -> None:
    env = RoyaleEnv(max_ticks=20)
    env.reset(seed=0)
    env.step(None)
    _, _, terminated, truncated, _ = env.step(None)
    assert truncated and not terminated
    with pytest.raises(RuntimeError):
        env.step(None)


@pytest.mark.parametrize('action', [
    (HAND_SIZE + 2, 0), (-1, 0),          # slot out of range
    (0, N_TILES), (0, -1), (3, 10_000),   # tile out of range
    0, 3, 6, -1, True,                    # bare ints other than NOOP / ABILITY
    (0,), (0, 1, 2), 1.5, (0.5, 3), 'ab', # not a (slot, tile) pair of ints
])
def test_malformed_action_raises_value_error(action: Any) -> None:
    env = RoyaleEnv()
    env.reset(seed=0)
    h = env.b.state_hash()
    with pytest.raises(ValueError):
        env.step(action)
    assert env.b.state_hash() == h and tick(env) == 0  # nothing happened
    env.step(None)


@pytest.mark.parametrize('kwargs', [
    {'team': 2}, {'team': -1},
    {'decision_ticks': 0}, {'decision_ticks': -10},
    {'shuffle': 3}, {'shuffle': -1},
    {'max_ticks': 0}, {'max_ticks': -5},
    {'deck': HOG_EQ_DECK[:7]}, {'deck': HOG_EQ_DECK + [1]}, {'deck': [HOG_EQ_DECK[0]] * 8},
    {'deck': HOG_EQ_DECK[:7] + [N_CARDS]}, {'deck': []},
    {'opp_deck': HOG_EQ_DECK[:4]}, {'opp_deck': []},
])
def test_bad_constructor_args_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RoyaleEnv(**kwargs)


# -- waiting -------------------------------------------------------------------------------

@pytest.mark.parametrize('wait', [None, NOOP, np.int64(NOOP), (NOOP, 0), (NOOP, 123), (NOOP, 99_999)])
def test_wait_forms_are_equivalent(wait: Action) -> None:
    ref = RoyaleEnv(opponent=RandomOpponent())
    env = RoyaleEnv(opponent=RandomOpponent())
    ref.reset(seed=5)
    env.reset(seed=5)
    for _ in range(15):  # past tick 90, so cards would have been legal
        ref_obs, ref_r, *_ = ref.step(None)
        obs, r, terminated, truncated, info = env.step(wait)
        assert same_obs(obs, ref_obs) and r == ref_r
        assert info['illegal'] is None and info['played'] is None and info['ability'] is False
    assert env.b.state_hash() == ref.b.state_hash()


# -- determinism ---------------------------------------------------------------------------

def run_trace(seed: int, team: int = 0, steps: int = 120) -> tuple[list[float], list[int], list[Any]]:
    env = RoyaleEnv(opponent=RandomOpponent(), team=team)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    rewards, hashes, played = [], [], []
    for _ in range(steps):
        _, r, terminated, truncated, info = env.step(random_action(env, rng))
        rewards.append(r)
        hashes.append(env.b.state_hash())
        played.append(info['played'])
        if terminated or truncated:
            break
    return rewards, hashes, played


@pytest.mark.parametrize('team', [0, 1])
def test_same_seed_same_actions_is_deterministic(team: int) -> None:
    a = run_trace(11, team)
    b = run_trace(11, team)
    assert a == b
    assert any(p is not None for p in a[2])  # the trace actually played cards


def test_different_seeds_give_different_games() -> None:
    env = RoyaleEnv()
    hands = set()
    for seed in range(6):
        env.reset(seed=seed)
        hands.add((tuple(hand(env)), env.state['players'][0]['next_card'] if env.state else None))
    assert len(hands) >= 5
    assert run_trace(1, steps=40)[1] != run_trace(2, steps=40)[1]


# -- illegal and legal plays ---------------------------------------------------------------

def test_card_at_tick_zero_is_too_early_and_becomes_a_wait() -> None:
    env, ref = RoyaleEnv(), RoyaleEnv()
    env.reset(seed=0)
    ref.reset(seed=0)
    before = hand(env)
    obs, r, terminated, truncated, info = env.step((0, PUSH_TILE))
    ref_obs, *_ = ref.step(None)
    assert info['illegal'] == 'TOO_EARLY' and info['played'] is None and info['ability'] is False
    assert r == 0.0 and not terminated and not truncated
    assert hand(env) == before and elixir_milli(env) == elixir_milli(ref)
    assert env.b.state_hash() == ref.b.state_hash() and same_obs(obs, ref_obs)


def test_illegal_penalty_is_charged() -> None:
    env = RoyaleEnv(illegal_penalty=0.25)
    env.reset(seed=0)
    _, r, *_ = env.step((0, PUSH_TILE))
    assert r == pytest.approx(-0.25)
    _, r, *_ = env.step(None)  # waiting is never penalised
    assert r == 0.0


@pytest.mark.parametrize('team', [0, 1])
def test_troop_on_enemy_side_is_refused(team: int) -> None:
    env, ref = RoyaleEnv(team=team, illegal_penalty=0.5), RoyaleEnv(team=team)
    env.reset(seed=2)
    ref.reset(seed=2)
    wait_until(env, FIRST_PLAY_TICK)
    wait_until(ref, FIRST_PLAY_TICK)
    slot = troop_slot(env)
    enemy_tile = 24 * COLS + 9  # own view: rows >= 16 are the enemy half
    assert not env.action_masks()[1][slot, enemy_tile]
    before = hand(env)
    _, r, _, _, info = env.step((slot, enemy_tile))
    ref.step(None)
    assert info['illegal'] == 'OUT_OF_TERRITORY' and info['played'] is None
    assert r == pytest.approx(-0.5)
    assert hand(env) == before and elixir_milli(env) == elixir_milli(ref)
    assert env.b.state_hash() == ref.b.state_hash()


@pytest.mark.parametrize('team', [0, 1])
def test_legal_play_spends_elixir_and_cycles_the_hand(team: int) -> None:
    env, ref = RoyaleEnv(team=team), RoyaleEnv(team=team)
    env.reset(seed=4)
    ref.reset(seed=4)
    wait_until(env, FIRST_PLAY_TICK)
    wait_until(ref, FIRST_PLAY_TICK)
    assert env.state is not None
    cards, tiles = env.action_masks()
    slot = int(np.flatnonzero(cards[:HAND_SIZE])[0])
    tile = int(np.flatnonzero(tiles[slot])[0])
    card = hand(env)[slot]
    cost = env.state['players'][team]['hand_costs'][slot]
    nxt = env.state['players'][team]['next_card']
    _, r, _, _, info = env.step((slot, tile))
    ref.step(None)
    assert info['illegal'] is None and info['played'] == card
    assert elixir_milli(ref) - elixir_milli(env) == cost * 1000
    assert info['elixir'] == pytest.approx(elixir_milli(env) / 1000)
    assert card not in hand(env) and hand(env)[slot] == nxt
    assert r == 0.0


# -- masks ---------------------------------------------------------------------------------

def assert_masks_match_simulator(env: RoyaleEnv) -> None:
    cards, tiles = env.action_masks()
    assert cards.shape == (N_CHOICES,) and tiles.shape == (HAND_SIZE, N_TILES)
    assert cards.dtype == bool and tiles.dtype == bool
    for slot in range(HAND_SIZE):
        expect = [env.b.check_deploy(env.team, slot, *tile_to_xy(t, env.team)) == OK for t in range(N_TILES)]
        assert tiles[slot].tolist() == expect, f"slot {slot}"
        assert cards[slot] == tiles[slot].any()
    assert cards[NOOP]
    assert cards[ABILITY] == (env.b.check_deploy(env.team, ABILITY_SLOT, 0, 0) == OK)


@pytest.mark.parametrize('team', [0, 1])
def test_action_masks_agree_with_check_deploy(team: int) -> None:
    env = RoyaleEnv(opponent=RandomOpponent(p_play=0.8), team=team)
    env.reset(seed=9)
    assert_masks_match_simulator(env)  # tick 0: everything too early
    assert not env.action_masks()[1].any()
    rng = np.random.default_rng(0)
    playable = 0
    for i in range(60):
        # a few plays of our own put units on the board; otherwise save elixir so cards are playable
        env.step(random_action(env, rng, p_play=1.0) if i in (10, 25, 40) else None)
        if i % 15 == 14:
            assert_masks_match_simulator(env)
            playable += int(env.action_masks()[1].any())
    assert playable >= 3  # the checks did cover states where cards were playable


@pytest.mark.parametrize('team', [0, 1])
def test_masked_legal_actions_are_accepted(team: int) -> None:
    def prefix() -> RoyaleEnv:
        e = RoyaleEnv(opponent=RandomOpponent(), team=team)
        e.reset(seed=21)
        wait_until(e, 150)
        return e

    probe = prefix()
    cards, tiles = probe.action_masks()
    rng = np.random.default_rng(team)
    legal = np.argwhere(tiles)
    assert len(legal) > 0
    for slot, tile in legal[rng.choice(len(legal), size=6, replace=False)]:
        env = prefix()
        card = hand(env)[slot]
        _, _, _, _, info = env.step((int(slot), int(tile)))
        assert info['illegal'] is None and info['played'] == card


@pytest.mark.parametrize('decision_ticks', [1, 7, 20])
def test_decision_ticks_sets_the_step_length(decision_ticks: int) -> None:
    env = RoyaleEnv(decision_ticks=decision_ticks)
    env.reset(seed=0)
    for k in range(1, 6):
        _, _, _, _, info = env.step(None)
        assert info['tick'] == tick(env) == k * decision_ticks


# -- whole episodes ------------------------------------------------------------------------

def test_all_wait_episode_against_noop_is_a_draw() -> None:
    env = RoyaleEnv(opponent=NoopOpponent(), decision_ticks=20)
    env.reset(seed=0)
    total, rewards, info = play_out(env, lambda e: None)
    assert total == 0.0 and all(r == 0.0 for r in rewards)
    assert info['winner'] == DRAW and info['crowns'] == (0, 0)
    assert env.done
    # the last step reported terminated, not truncated
    env2 = RoyaleEnv(decision_ticks=20)
    env2.reset(seed=0)
    while True:
        _, _, terminated, truncated, _ = env2.step(None)
        if terminated or truncated:
            assert terminated and not truncated
            break


def expected_total(env: RoyaleEnv) -> float:
    assert env.state is not None
    me, op = env.state['players'][env.team], env.state['players'][1 - env.team]
    total = env.tower_reward * (towers_lost(op) - towers_lost(me))
    if env.state['winner'] == env.team:
        total += env.win_reward
    elif env.state['winner'] != DRAW:
        total -= env.win_reward
    return total


@pytest.mark.parametrize('team,seed', [(0, 3), (1, 7)])
def test_reward_accounting_over_a_full_game(team: int, seed: int) -> None:
    env = RoyaleEnv(opponent=RandomOpponent(p_play=0.7), team=team, decision_ticks=10,
                    tower_reward=0.5, win_reward=2.0)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    total, _, info = play_out(env, lambda e: random_action(e, rng, p_play=0.7))
    assert env.state is not None and env.state['game_over']
    assert total == pytest.approx(expected_total(env), abs=1e-9)
    me, op = env.state['players'][team], env.state['players'][1 - team]
    assert towers_lost(me) + towers_lost(op) > 0  # the game was not trivially empty
    assert info['crowns'] == (me['crowns'], op['crowns'])


def test_team1_observation_and_masks_are_in_own_view() -> None:
    env = RoyaleEnv(team=1, deck=PUSH_DECK, shuffle=0)
    obs, _ = env.reset(seed=0)
    assert env.state is not None
    assert same_obs(obs, encode(1, env.state))
    wait_until(env, FIRST_PLAY_TICK)
    tiles = env.action_masks()[1].reshape(HAND_SIZE, ROWS, COLS)
    assert tiles[0, :ROWS // 2].any() and not tiles[0, ROWS // 2:].any()  # troops: own (low) rows
    assert_masks_match_simulator(env)
    obs, *_ = env.step((0, PUSH_TILE))  # Mighty Miner at an own-view tile
    mine = obs[1][(obs[2] != 0) & (obs[1][:, 0] == 1)]
    assert len(mine) == 1 and mine[0, 2] < 0.5  # own side is low y in the agent's view
    # ... and it really stands on team 1's (high-y) half of the simulator's arena
    sim_units = [e for e in env.state['entities'] if e[F['team']] == 1 and e[F['kind']] not in TOWER_KINDS]
    assert len(sim_units) == 1 and sim_units[0][F['y']] > ARENA_H / 2


@pytest.mark.parametrize('team', [0, 1])
def test_winning_by_unopposed_push_pays_win_reward(team: int) -> None:
    env = RoyaleEnv(team=team, deck=PUSH_DECK, shuffle=0, win_reward=1.5, tower_reward=0.25)
    env.reset(seed=0)
    total, rewards, info = play_out(env, push_action)
    assert info['winner'] == team and info['crowns'] == (3, 0)
    assert env.state is not None and env.state['game_over']
    assert rewards[-1] >= 1.5  # the terminal step carries +win_reward
    assert total == pytest.approx(expected_total(env)) and total > 1.5
    assert tick(env) < 1000


@pytest.mark.parametrize('max_ticks,end', [(100, 100), (95, 100)])
def test_max_ticks_truncates(max_ticks: int, end: int) -> None:
    env = RoyaleEnv(max_ticks=max_ticks, decision_ticks=10)
    env.reset(seed=0)
    while True:
        _, _, terminated, truncated, info = env.step(None)
        assert not terminated
        if truncated:
            break
        assert info['tick'] < max_ticks
    assert info['tick'] == end and info['winner'] == -1 and env.done
    with pytest.raises(RuntimeError):
        env.step(None)


# -- opponents -----------------------------------------------------------------------------

@pytest.mark.parametrize('team', [0, 1])
def test_random_opponent_only_issues_accepted_commands(team: int) -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], seed=1)
    opp = RandomOpponent(p_play=1.0, seed=2)
    accepted = 0
    for _ in range(400):
        cmd = opp(b, team)
        if cmd is None:
            b.step([], 10)
            continue
        assert len(cmd) == 4 and cmd[0] == team and 0 <= cmd[1] < HAND_SIZE
        (card, reason, *_), = b.step([cmd], 10)
        assert reason == OK, DEPLOY_REASONS[reason]
        accepted += 1
        if get_state(b)['game_over']:
            break
    assert accepted >= 10


def opponent_trace(opp: RandomOpponent, seed: int) -> list[Command | None]:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK], seed=seed)
    out = []
    for _ in range(80):
        cmd = opp(b, 1)
        out.append(cmd)
        b.step([cmd] if cmd else [], 10)
    return out


def test_random_opponent_is_reproducible_per_seed() -> None:
    a = opponent_trace(RandomOpponent(seed=4), 0)
    assert a == opponent_trace(RandomOpponent(seed=4), 0)
    assert any(c is not None for c in a) and any(c is None for c in a)
    assert a != opponent_trace(RandomOpponent(seed=5), 0)
    reused = RandomOpponent(seed=99)
    opponent_trace(reused, 0)
    reused.reset(4)
    assert opponent_trace(reused, 0) == a


def test_noop_opponent_never_plays() -> None:
    b = make_battle()
    new_game(b, [HOG_EQ_DECK, HOG_EQ_DECK])
    b.step([], 200)
    assert NoopOpponent()(b, 1) is None


def test_policy_opponent_self_play_runs_to_the_end() -> None:
    torch.manual_seed(0)
    policy = Policy()
    env = RoyaleEnv(opponent=PolicyOpponent(policy), decision_ticks=20)
    obs, _ = env.reset(seed=0)
    played = 0
    while True:
        cards, tiles = env.action_masks()
        obs, _, terminated, truncated, info = env.step(choose(policy, obs, cards, tiles))
        assert info['illegal'] is None  # masked choices are always accepted
        played += info['played'] is not None
        if terminated or truncated:
            break
    assert terminated and not truncated and info['winner'] in (0, 1, DRAW)
    assert played > 0
    assert env.state is not None
    assert len(env.state['players'][1]['deck']) == 8


# -- hero ability --------------------------------------------------------------------------

@pytest.mark.parametrize('team', [0, 1])
def test_ability_needs_a_mighty_miner_on_the_board(team: int) -> None:
    env, ref = RoyaleEnv(team=team, deck=MM_FIRST, shuffle=0), RoyaleEnv(team=team, deck=MM_FIRST, shuffle=0)
    env.reset(seed=0)
    ref.reset(seed=0)
    wait_until(env, FIRST_PLAY_TICK)
    wait_until(ref, FIRST_PLAY_TICK)
    assert not env.action_masks()[0][ABILITY]
    _, r, _, _, info = env.step(ABILITY)
    ref.step(None)
    assert info['illegal'] == 'NO_HERO' and info['ability'] is False and info['played'] is None
    assert env.b.state_hash() == ref.b.state_hash() and r == 0.0

    assert hand(env)[0] == MM
    _, _, _, _, info = env.step((0, PUSH_TILE))
    assert info['played'] == MM
    assert env.action_masks()[0][ABILITY]
    before = elixir_milli(env)
    _, _, _, _, info = env.step((ABILITY, 0))
    assert info['ability'] is True and info['illegal'] is None and info['played'] is None
    assert elixir_milli(env) < before  # the button costs elixir (more than 10 ticks of regen)
    assert not env.action_masks()[0][ABILITY]  # spent


# -- towers_lost ---------------------------------------------------------------------------

@pytest.mark.parametrize('hp,lost', [
    ([4824, 3052, 3052], 0.0), ([4824, 0, 3052], 1.0), ([2412, 3052, 1526], 1.0),
    ([0, 0, 0], 3.0), ([4824, 3052, 3051], 1 / 3052),
])
def test_towers_lost(hp: list[int], lost: float) -> None:
    player: State = {'tower_hp': hp, 'tower_max_hp': [4824, 3052, 3052]}
    assert towers_lost(player) == pytest.approx(lost)
