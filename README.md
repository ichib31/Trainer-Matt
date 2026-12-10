# Trainer-Matt

A Clash Royale bot that learns to play the Hog Rider + Earthquake deck in the
[`royalesim`](https://pypi.org/project/royalesim/) battle simulator: first by copying human
replays (imitation learning), then by playing games (reinforcement learning).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # test suite
.venv/bin/python -m mypy          # type check
```

## Pipeline

```sh
python peek.py                                   # download replays, keep Hog-Earthquake games
python converter.py hog_eq_replays.parquet il_dataset.npz   # replays -> (state, move) rows
python train_il.py il_dataset.npz --out policy_il.pt        # copy the humans
python train_rl.py --init policy_il.pt --opponent self --out policy_rl.pt   # improve by playing
python evaluate.py --policy policy_rl.pt --opponent random --games 50
python main.py --policy policy_rl.pt             # watch one game's result
```

## Files

| File | What it does |
|---|---|
| `sim.py` | Simulator setup pinned to one card table; board geometry, deck and shared constants. |
| `encode.py` | Game state → network inputs, always from the player's own side of the board. |
| `model.py` | `Policy`: picks one of 6 choices (4 hand cards, wait, hero ability) and a tile per card. |
| `agent.py` | Legal-move masks, tile ↔ coordinate conversion, and move selection. |
| `env.py` | `RoyaleEnv`, a Gymnasium-style environment, plus random / idle / self-play opponents. |
| `peek.py` | Downloads the replay set and filters it to Hog-Earthquake decks. |
| `converter.py` | Re-runs replays in the simulator to rebuild the states humans acted on. |
| `train_il.py` | Behaviour cloning on the converted replays. |
| `train_rl.py` | REINFORCE against a random, idle or self-play opponent. |
| `evaluate.py` | Win rate of a checkpoint against an opponent. |
| `main.py` | Plays one game and prints the result. |

## The environment

```python
from env import RoyaleEnv, RandomOpponent

env = RoyaleEnv(opponent=RandomOpponent())
obs, info = env.reset(seed=0)
card_mask, tile_masks = env.action_masks()      # [6] and [4, 576], True = allowed
obs, reward, terminated, truncated, info = env.step((slot, tile))
```

- **Action**: `(slot, tile)`. Slots 0–3 are hand cards, 4 waits, 5 presses the hero ability.
  Tiles are `row * 18 + col` in the player's own view (own side at low rows).
- **Observation**: the tuple from `encode.encode`. It holds only what the player can see: own
  elixir and hand, both sides' towers, and every unit on the board.
- **Reward**: tower health removed from the enemy minus tower health lost (in towers), plus
  +1 / −1 for a win / loss. Weights are constructor arguments.
- A step is 10 simulator ticks (half a second) by default. A refused action becomes a wait and
  is named in `info["illegal"]`.

## How replays become training data

A replay lists only which card was played, when and where. `converter.py` rebuilds the board by
running both players' moves through the simulator:

- The original shuffle is not recorded, so each deck's starting order is worked out from the
  order its cards were played.
- A training row is the state at the recorded tick of the move. If the simulator's elixir is
  briefly short (it runs up to about one elixir behind the real players early on), the move waits
  up to 3 seconds and the row is taken when it becomes affordable.
- A placement the simulator refuses at the edge of the deploy area moves to the nearest legal
  tile within two tiles.
- "Wait" rows are sampled every 20 ticks when the player could afford a card and chose not to play.
- Dropped: games where fewer than 90% of the moves could be reproduced, and games with a tower
  troop other than the Tower Princess (`--keep-tower-troops` keeps them).

### Results so far

Of the 6,488 filtered replays, 559 are dropped for tower troops and 5,827 of the rest are kept,
giving 1,167,302 rows (250,301 card plays, 12,383 ability presses, 904,618 waits).

| Fidelity of the rebuilt games | |
|---|---|
| Human moves the simulator accepts | 99.4% |
| Mean gap to the real final tower health | 0.12 of a tower |
| Same winner as the real game | 76% (3,309 of 4,369 decided) |

Four epochs of `train_il.py` on that set, with sampled moves (`evaluate.py`):

| Match-up | Wins |
|---|---|
| Untrained network vs random player | 13 of 100 |
| Imitation vs random player | 99 of 100 |
| Imitation vs untrained network | 50 of 50 |

With `--greedy` a cloned policy almost never plays a card, because waiting is the most likely
choice at nearly every single moment. `train_rl.py` has only been smoke-tested (a few updates);
no RL result is claimed yet.

### Known limits

- Rebuilt states are approximations. About a quarter of rebuilt games end with a different
  winner from the real one, and the gap grows over a match, so late-game rows are less
  trustworthy than early ones.
- Starting both players at 6 elixir (`--start-elixir 6000`) reproduces the real games better
  (84% same winner on a 300-game sample, against 77%), but the elixir value in training rows
  is then up to one higher than `RoyaleEnv` shows the bot. The default stays at the real 5.
- The random player and an untrained network are weak opponents; nothing here shows the bot
  plays like a strong human.
- Evolved Mirror is not supported by the simulator and is played as plain Mirror.
- The opponent's hand and elixir are hidden from the policy, as in the real game.
