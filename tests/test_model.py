from __future__ import annotations

from pathlib import Path

import pytest
import torch

from agent import obs_to_tensors
from encode import GLOB_DIM, MAX_UNITS, UNIT_DIM, encode
from model import Policy, load_policy, save_policy
from sim import (HAND_SIZE, HOG_EQ_DECK, N_CARDS, N_CHOICES, N_TILES, N_UNIT_TYPES, get_state, make_battle,
                 new_game)

Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def batch(size: int, n_units: int = 10, seed: int = 0) -> Inputs:
    """Random but well-formed inputs: `n_units` real unit rows, the rest zero padding."""
    g = torch.Generator().manual_seed(seed)
    glob = torch.rand(size, GLOB_DIM, generator=g)
    units = torch.zeros(size, MAX_UNITS, UNIT_DIM)
    units[:, :n_units] = torch.rand(size, n_units, UNIT_DIM, generator=g)
    unit_ids = torch.zeros(size, MAX_UNITS, dtype=torch.long)
    unit_ids[:, :n_units] = torch.randint(1, N_UNIT_TYPES + 1, (size, n_units), generator=g)
    hand_ids = torch.randint(1, N_CARDS + 1, (size, HAND_SIZE), generator=g)
    next_id = torch.randint(1, N_CARDS + 1, (size,), generator=g)
    return glob, units, unit_ids, hand_ids, next_id


def policy(seed: int = 0) -> Policy:
    torch.manual_seed(seed)
    return Policy()


def run(p: Policy, x: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return p(*x)


@pytest.mark.parametrize("size", [1, 7])
def test_output_shapes(size: int) -> None:
    which, where = run(policy(), batch(size))
    assert which.shape == (size, N_CHOICES) == (size, 6)
    assert where.shape == (size, HAND_SIZE, N_TILES) == (size, 4, 576)
    assert which.dtype == where.dtype == torch.float32
    assert torch.isfinite(which).all() and torch.isfinite(where).all()


def test_batch_rows_are_independent() -> None:
    p = policy()
    x = batch(5)
    which, where = run(p, x)
    for i in range(5):
        glob, units, unit_ids, hand_ids, next_id = (t[i:i + 1] for t in x)
        w1, t1 = run(p, (glob, units, unit_ids, hand_ids, next_id))
        torch.testing.assert_close(w1[0], which[i])
        torch.testing.assert_close(t1[0], where[i])


def test_real_observation() -> None:
    b = new_game(make_battle(), [HOG_EQ_DECK, HOG_EQ_DECK])
    which, where = run(policy(), obs_to_tensors(encode(1, get_state(b))))
    assert which.shape == (1, N_CHOICES) and where.shape == (1, HAND_SIZE, N_TILES)


def test_embedding_tables_cover_the_largest_shifted_id() -> None:
    p = policy()
    assert p.card_emb.num_embeddings >= N_CARDS + 1
    assert p.unit_emb.num_embeddings >= N_UNIT_TYPES + 1
    assert p.card_emb.padding_idx == 0 and p.unit_emb.padding_idx == 0
    glob, units, unit_ids, hand_ids, next_id = batch(2)
    unit_ids[:, 0] = N_UNIT_TYPES
    hand_ids[:, 0] = N_CARDS
    next_id[:] = N_CARDS
    which, where = run(p, (glob, units, unit_ids, hand_ids, next_id))
    assert torch.isfinite(which).all() and torch.isfinite(where).all()


@pytest.mark.parametrize("garbage", [1.0, -1e6, 1e30, float('nan'), float('inf')])
def test_padded_unit_rows_never_change_the_output(garbage: float) -> None:
    p = policy()
    glob, units, unit_ids, hand_ids, next_id = batch(3, n_units=5)
    clean = run(p, (glob, units, unit_ids, hand_ids, next_id))
    dirty_units = units.clone()
    dirty_units[:, 5:] = garbage
    dirty_units[:, 40:] = torch.randn(3, MAX_UNITS - 40, UNIT_DIM) * 1e3
    dirty = run(p, (glob, dirty_units, unit_ids, hand_ids, next_id))
    assert torch.equal(clean[0], dirty[0]) and torch.equal(clean[1], dirty[1])


def test_padded_unit_rows_do_not_leak_into_gradients() -> None:
    p = policy()
    glob, units, unit_ids, hand_ids, next_id = batch(2, n_units=5)
    units[:, 5:] = float('nan')
    which, where = p(glob, units, unit_ids, hand_ids, next_id)
    (which.sum() + where.sum()).backward()
    for name, param in p.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_unit_row_order_does_not_matter() -> None:
    p = policy()
    glob, units, unit_ids, hand_ids, next_id = batch(2, n_units=6)
    perm = torch.randperm(MAX_UNITS, generator=torch.Generator().manual_seed(3))
    which, where = run(p, (glob, units, unit_ids, hand_ids, next_id))
    which2, where2 = run(p, (glob, units[:, perm], unit_ids[:, perm], hand_ids, next_id))
    torch.testing.assert_close(which, which2)
    torch.testing.assert_close(where, where2)


def test_empty_board_gives_finite_outputs() -> None:
    which, where = run(policy(), batch(4, n_units=0))
    assert torch.isfinite(which).all() and torch.isfinite(where).all()


def test_gradients_reach_every_parameter() -> None:
    p = policy()
    which, where = p(*batch(4))
    (which.pow(2).sum() + where.pow(2).sum()).backward()
    names = {name.split('.')[0] for name, _ in p.named_parameters()}
    assert names == {'card_emb', 'unit_emb', 'unit_layer', 'body', 'which_head', 'where_head'}
    for name, param in p.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name
    # the padding rows of the embeddings stay fixed at zero
    for emb in (p.card_emb, p.unit_emb):
        assert emb.weight.grad is not None and not emb.weight.grad[0].any()
    assert not p.card_emb.weight[0].any() and not p.unit_emb.weight[0].any()


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    p = policy(5)
    x = batch(3)
    path = tmp_path / "policy.pt"
    save_policy(p, str(path))
    q = load_policy(str(path))
    assert isinstance(q, Policy)
    for (k1, v1), (k2, v2) in zip(p.state_dict().items(), q.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    a, b = run(p, x), run(q, x)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_load_policy_without_a_path_gives_a_fresh_policy() -> None:
    assert isinstance(load_policy(), Policy)
    assert isinstance(load_policy(None), Policy)


def test_same_seed_same_initial_weights() -> None:
    a, b, c = policy(11), policy(11), policy(12)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert sa.keys() == sb.keys() == sc.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)
