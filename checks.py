import json
from collections import Counter, defaultdict
from sim import make_battle
from encode import encode
from agent import act 
from model import Policy
from converter import card_map, tower_map, parse_game, find_cycle

import pandas as pd

card_names = ['HogRider', 'Earthquake', 'Cannon', 'Firecracker',
              'MightyMiner', 'Skeletons', 'ElectroSpirit', 'Log']
b = make_battle()
ids = {row[0]: i for i, row in enumerate(json.loads(b.catalogue_json()))}
deck = [ids[n] for n in card_names]

def check_encoder_shapes(deck):
    b = make_battle()
    b.reset(seed=0, decks=[deck, deck], shuffle=1, start_tick=0, elixir_milli=[5000,5000], tower_hp=None, spawns=[])
    b.step([], 100)
    s = json.loads(b.state_json())
    glob, units, unit_ids, hand_ids, next_id = encode(0, s)
    assert glob.shape == (9,)
    assert units.shape == (64, 5)

def check_self_play(deck):
    policy = Policy()
    b = make_battle()
    b.reset(seed=0, decks=[deck, deck], shuffle=1, start_tick=0, elixir_milli=[5000,5000], tower_hp=None, spawns=[])
    while not json.loads(b.state_json())['game_over']:
        cmds = [c for c in (act(policy, 1, b), act(policy, 0, b)) if c is not None]
        result = b.step(cmds, 10)
    assert json.loads(b.state_json())['game_over'], "game never ended"

card_keys, tower_keys = set(), set()

for pj in pd.read_parquet('hog_eq_replays.parquet')['payload_json']:
    p = json.loads(pj)
    for side in ('team', 'opponent'):
        pl = p["battle"][side]["players"][0]
        for c in pl['deck']:
            card_keys.add(c["card_key"])
        tower_keys.add(pl["tower_card"]["card_key"])

def check_parse_all():
    bad = Counter()
    examples = {}                       # one game id per problem

    def fail(problem, game):
        bad[problem] += 1
        examples.setdefault(problem, game["id"])

    payloads = pd.read_parquet("hog_eq_replays.parquet")["payload_json"]
    for pj in payloads:
        game = parse_game(pj)

        for side in game["sides"].values():
            deck_ids = {cid for cid, form, level in side["deck"]}
            if len(side["deck"]) != 8 or len(deck_ids) != 8:
                fail("deck size", game)

            ticks = [m[0] for m in side["moves"]]
            if ticks != sorted(ticks):
                fail("ticks go backward", game)

            for tick, kind, cid, x, y in side["moves"]:
                if kind == "play" and cid not in deck_ids:
                    fail("card not in deck", game)
                if kind == "ability" and cid is None:
                    fail("ability without card", game)

        t = game["sides"]["team"]["crowns"]
        o = game["sides"]["opponent"]["crowns"]
        if t == o:
            fail("equal crowns", game)
        elif (t > o) != (game["result"] == "victory"):
            fail("result mismatch", game)

    print(len(payloads), "games", dict(bad))
    print(examples)

def check_card_names():
    missing = set()
    for key in card_keys:
        try:
            card_map(key)
        except KeyError as e:
            missing.add(key, str(e))
    print("missing: ", missing)

check_card_names()
check_parse_all()

def check_cycles():
    solved, failed = 0, []
    for pj in pd.read_parquet("hog_eq_replays.parquet")["payload_json"]:
        game = parse_game(pj)
        for name, side in game["sides"].items():
            deck = [cid for cid, form, level in side["deck"]]
            plays = [m[2] for m in side["moves"] if m[1] == "play"]
            if find_cycle(deck, plays, game["id"]) is None:
                failed.append((game["id"], name))
            else:
                solved += 1

    print("solved", solved, "failed", len(failed))
    print(failed[:5])

check_cycles()

