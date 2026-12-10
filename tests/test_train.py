"""Smoke tests for train_il.py, train_rl.py and evaluate.py (no real training)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import train_il
import train_rl
from converter import Samples
from encode import Obs
from env import Action, Info, RandomOpponent, RoyaleEnv
from evaluate import evaluate
from model import Policy, load_policy
from sim import HAND_SIZE, N_TILES, NOOP

N_GAMES = 4


def _random_games(n_games: int, seed: int = 0) -> Samples:
    """Rows from short env games where the agent plays a random legal card about half the time."""
    rng = np.random.default_rng(seed)
    samples = Samples()
    env = RoyaleEnv(opponent=RandomOpponent(seed=seed), decision_ticks=20, max_ticks=500)
    for game in range(n_games):
        env.reset(seed=seed + game)
        done = False
        while not done:
            card_mask, tile_masks = env.action_masks()
            cards = np.flatnonzero(card_mask[:HAND_SIZE])
            slot, tile = NOOP, -1
            if len(cards) and rng.random() < 0.5:
                slot = int(rng.choice(cards))
                tile = int(rng.choice(np.flatnonzero(tile_masks[slot])))
            assert env.state is not None
            samples.add(0, env.state, card_mask, slot, tile, game)
            *_, terminated, truncated, _ = env.step((slot, max(tile, 0)))
            done = terminated or truncated
    return samples


@pytest.fixture(scope='module')
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    samples = _random_games(N_GAMES)
    slots = np.array(samples.slot)
    assert (slots < HAND_SIZE).sum() >= 5 and (slots == NOOP).sum() >= 5
    path = tmp_path_factory.mktemp('il') / 'tiny.npz'
    arrays: dict[str, Any] = samples.arrays()  # Any: numpy's savez stub mistypes **kwargs
    np.savez(path, **arrays)
    return path


@pytest.fixture(scope='module')
def data(dataset: Path) -> train_il.Batch:
    return train_il.load_dataset(str(dataset))


# -- train_il ------------------------------------------------------------------------------


def test_load_dataset_dtypes_and_shapes(data: train_il.Batch) -> None:
    n = data['slot'].shape[0]
    expected = {
        'glob': ((n, 9), torch.float32), 'units': ((n, 64, 5), torch.float32),
        'unit_ids': ((n, 64), torch.int64), 'hand_ids': ((n, 4), torch.int64),
        'next_id': ((n,), torch.int64), 'card_mask': ((n, 6), torch.bool),
        'slot': ((n,), torch.int64), 'tile': ((n,), torch.int64), 'game': ((n,), torch.int64),
    }
    assert set(data) == set(expected)
    for k, (shape, dtype) in expected.items():
        assert tuple(data[k].shape) == shape, k
        assert data[k].dtype == dtype, k
    assert set(data['game'].tolist()) == set(range(N_GAMES))
    card = data['slot'] < HAND_SIZE
    assert (data['tile'][card] >= 0).all() and (data['tile'][~card] == -1).all()
    # the policy accepts the loaded tensors as they are
    which, where = train_il.policy_outputs(Policy(), data)
    assert which.shape == (n, 6) and where.shape == (n, 4, N_TILES)


def test_split_by_game_is_disjoint(data: train_il.Batch) -> None:
    n = data['slot'].shape[0]
    for seed in range(3):
        tr, va = train_il.split_by_game(data, 0.25, seed)
        tg, vg = set(tr['game'].tolist()), set(va['game'].tolist())
        assert tg and vg and not tg & vg
        assert tg | vg == set(range(N_GAMES))
        assert tr['slot'].shape[0] + va['slot'].shape[0] == n
    tr, va = train_il.split_by_game(data, 0.0, 0)
    assert tr['slot'].shape[0] == n and va['slot'].shape[0] == 0
    a, _ = train_il.split_by_game(data, 0.5, 7)
    b, _ = train_il.split_by_game(data, 0.5, 7)
    assert torch.equal(a['game'], b['game'])


def _card_and_wait_rows(data: train_il.Batch, k: int = 8) -> train_il.Batch:
    card = torch.where(data['slot'] < HAND_SIZE)[0][:k]
    wait = torch.where(data['slot'] == NOOP)[0][:k]
    return train_il.subset(data, torch.cat([card, wait]))


def test_bc_loss_finite_when_label_is_only_legal_or_masked(data: train_il.Batch) -> None:
    torch.manual_seed(0)
    policy = Policy()
    batch = _card_and_wait_rows(data)
    rows = torch.arange(batch['slot'].shape[0])

    only = dict(batch)
    only['card_mask'] = torch.zeros_like(batch['card_mask'])
    only['card_mask'][rows, batch['slot']] = True
    loss, m = train_il.bc_loss(policy, only)
    assert torch.isfinite(loss)
    assert m['which_acc'] == 1.0 and m['card_acc'] == 1.0  # the label is the only choice left

    for mask in (torch.zeros_like(batch['card_mask']), ~only['card_mask']):  # label wrongly masked
        bad = dict(batch)
        bad['card_mask'] = mask
        loss, m = train_il.bc_loss(policy, bad)
        assert torch.isfinite(loss) and math.isfinite(m['loss'])
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
        policy.zero_grad()


def test_bc_loss_ignores_tile_on_non_card_rows(data: train_il.Batch) -> None:
    torch.manual_seed(0)
    policy = Policy()
    batch = _card_and_wait_rows(data)
    other = dict(batch)
    non_card = batch['slot'] >= HAND_SIZE
    assert non_card.any()
    other['tile'] = torch.where(non_card, torch.full_like(batch['tile'], 12345), batch['tile'])
    l1, m1 = train_il.bc_loss(policy, batch)
    l2, m2 = train_il.bc_loss(policy, other)
    assert l1.item() == l2.item() and m1 == m2

    waits = train_il.subset(data, torch.where(data['slot'] == NOOP)[0][:4])
    waits['tile'] = torch.full_like(waits['tile'], 777)
    loss, m = train_il.bc_loss(policy, waits)
    assert torch.isfinite(loss) and m['tile_loss'] == 0.0 and m['card_rows'] == 0
    assert math.isnan(m['tile_acc']) and math.isnan(m['card_acc'])


def test_bc_loss_wait_weight_changes_loss(data: train_il.Batch) -> None:
    torch.manual_seed(0)
    policy = Policy()
    batch = _card_and_wait_rows(data)
    _, m1 = train_il.bc_loss(policy, batch, wait_weight=1.0)
    _, m2 = train_il.bc_loss(policy, batch, wait_weight=0.1)
    assert m1['which_loss'] != pytest.approx(m2['which_loss'])
    assert m1['which_acc'] == m2['which_acc']


def test_bc_loss_goes_down_on_one_batch(data: train_il.Batch) -> None:
    torch.manual_seed(0)
    policy = Policy()
    batch = _card_and_wait_rows(data, k=16)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    first, _ = train_il.bc_loss(policy, batch)
    for _ in range(40):
        loss, _ = train_il.bc_loss(policy, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
    last, m = train_il.bc_loss(policy, batch)
    assert last.item() < 0.5 * first.item()
    assert m['which_acc'] > 0.9


def test_train_il_writes_loadable_checkpoint(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / 'policy.pt'
    result = train_il.train(str(dataset), str(out), epochs=2, batch_size=32, lr=1e-3, val_frac=0.25,
                            wait_weight=0.5, seed=0, device='cpu')
    assert out.exists()
    loaded = load_policy(str(out))
    assert isinstance(loaded, Policy)
    assert result['train_rows'] > 0 and result['val_rows'] > 0
    assert math.isfinite(result['train']['loss']) and math.isfinite(result['val']['loss'])
    assert 0.0 <= result['val']['which_acc'] <= 1.0


# -- train_rl ------------------------------------------------------------------------------


def _short_env() -> RoyaleEnv:
    return RoyaleEnv(opponent=RandomOpponent(), decision_ticks=30, max_ticks=300)


def test_returns_matches_hand_computation() -> None:
    r = train_rl.returns([1.0, 0.0, 2.0], 0.5)
    assert torch.allclose(r, torch.tensor([1.0 + 0.0 + 0.25 * 2.0, 0.0 + 0.5 * 2.0, 2.0]))
    assert torch.allclose(train_rl.returns([1.0, 1.0], 1.0), torch.tensor([2.0, 1.0]))
    assert train_rl.returns([], 0.9).numel() == 0


def test_run_episode_log_probs_have_grad() -> None:
    torch.manual_seed(0)
    env = _short_env()
    ep = train_rl.run_episode(env, Policy(), seed=1)
    assert ep.steps == len(ep.rewards) == 10
    assert ep.log_probs.shape == ep.entropies.shape == (ep.steps,)
    assert ep.log_probs.requires_grad and ep.entropies.requires_grad
    assert torch.isfinite(ep.log_probs).all() and (ep.log_probs <= 0).all()
    assert sum(ep.rewards) == ep.total
    assert 'winner' in ep.info and 'crowns' in ep.info

    greedy = train_rl.run_episode(env, Policy(), seed=3, greedy=True)
    assert greedy.steps == 10 and greedy.log_probs.requires_grad


def test_update_changes_parameters() -> None:
    torch.manual_seed(0)
    policy = Policy()
    env = _short_env()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in policy.parameters()]
    eps = [train_rl.run_episode(env, policy, seed=s) for s in range(2)]
    loss = train_rl.update(opt, eps, gamma=0.99, entropy_coef=0.01)
    assert math.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))


def test_train_rl_self_play_writes_checkpoint(tmp_path: Path) -> None:
    out = tmp_path / 'rl.pt'
    result = train_rl.train(episodes=4, batch=2, opponent='self', init=None, out=str(out), lr=1e-3,
                            gamma=0.99, entropy_coef=0.01, seed=0, refresh_every=1,
                            decision_ticks=30, max_ticks=200)
    assert out.exists() and isinstance(load_policy(str(out)), Policy)
    assert result['updates'] == 2 and result['episodes'] == 4
    assert all(math.isfinite(h['loss']) for h in result['history'])


# -- evaluate ------------------------------------------------------------------------------


@pytest.mark.parametrize('greedy', [True, False])
def test_evaluate_counts_and_repeats(greedy: bool) -> None:
    torch.manual_seed(0)
    policy = Policy()
    a = evaluate(policy, 'random', games=3, seed=5, greedy=greedy, decision_ticks=30, max_ticks=300)
    b = evaluate(policy, 'random', games=3, seed=5, greedy=greedy, decision_ticks=30, max_ticks=300)
    assert a == b
    assert a['wins'] + a['draws'] + a['losses'] == 3
    assert 0.0 <= a['win_rate'] <= 1.0
    c = evaluate(policy, RandomOpponent(seed=1), games=2, seed=0, decision_ticks=30, max_ticks=300)
    assert c['wins'] + c['draws'] + c['losses'] == 2


class RecordingEnv(RoyaleEnv):
    """RoyaleEnv that keeps every step's info."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.infos: list[Info] = []

    def step(self, action: Action) -> tuple[Obs, float, bool, bool, Info]:
        out = super().step(action)
        self.infos.append(out[4])
        return out


def test_run_episode_only_makes_legal_moves() -> None:
    """Choices come from env.action_masks(), so the env never has to refuse one."""
    torch.manual_seed(0)
    env = RecordingEnv(opponent=RandomOpponent(), decision_ticks=20, max_ticks=800)
    ep = train_rl.run_episode(env, Policy(), seed=2)
    assert len(env.infos) == ep.steps == 40
    assert all(info['illegal'] is None for info in env.infos)
    assert any(info['played'] is not None for info in env.infos)  # it did play cards
