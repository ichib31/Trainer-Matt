from __future__ import annotations

import torch
import torch.nn as nn

from encode import GLOB_DIM, UNIT_DIM
from sim import N_CARDS, N_UNIT_TYPES, N_TILES, HAND_SIZE, N_CHOICES


class Policy(nn.Module):
    """Two-headed policy.

    which: [B, 6]       logits over the 4 hand slots, "wait" and "use hero ability"
    where: [B, 4, 576]  tile logits for each hand slot, so placement depends on the card played
    """

    def __init__(self, hidden: int = 64, n_cards: int = N_CARDS + 1,
                 n_unit_types: int = N_UNIT_TYPES + 1) -> None:
        super().__init__()
        # id 0 is padding in both tables (encode.py shifts real ids up by one)
        self.card_emb = nn.Embedding(n_cards, 16, padding_idx=0)
        self.unit_emb = nn.Embedding(n_unit_types, 16, padding_idx=0)
        self.unit_layer = nn.Linear(16 + UNIT_DIM, hidden)
        self.body = nn.Sequential(
            nn.Linear(GLOB_DIM + hidden + HAND_SIZE * 16 + 16, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.which_head = nn.Linear(hidden, N_CHOICES)
        self.where_head = nn.Linear(hidden, HAND_SIZE * N_TILES)

    def forward(self, glob: torch.Tensor, units: torch.Tensor, unit_ids: torch.Tensor,
                hand_ids: torch.Tensor, next_card_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hand = self.card_emb(hand_ids)
        hand = hand.flatten(start_dim=1)
        nxt = self.card_emb(next_card_id)
        valid = (unit_ids != 0).unsqueeze(-1)
        units = units.masked_fill(~valid, 0.0)  # padded rows contribute nothing, even if they hold NaN/inf
        uid = self.unit_emb(unit_ids)
        u = torch.cat([uid, units], dim=-1)
        u = torch.relu(self.unit_layer(u))

        mask = valid.float()
        count = mask.sum(dim=1).clamp(min=1)
        board = (u * mask).sum(dim=1) / count

        join = torch.cat([glob, board, hand, nxt], dim=-1)

        h = self.body(join)
        where = self.where_head(h).view(-1, HAND_SIZE, N_TILES)
        return self.which_head(h), where


def save_policy(policy: Policy, path: str) -> None:
    torch.save(policy.state_dict(), path)


def load_policy(path: str | None = None) -> Policy:
    """A fresh policy, or one restored from a checkpoint written by `save_policy`."""
    policy = Policy()
    if path:
        policy.load_state_dict(torch.load(path, map_location='cpu'))
    return policy
