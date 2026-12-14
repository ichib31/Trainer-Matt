import json
from collections import Counter, defaultdict
from sim import make_battle
from encode import encode
from agent import act 
from model import Policy
from converter import card_map, tower_map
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

print(len(card_keys), sorted(card_keys))
print(sorted(tower_keys))
check_encoder_shapes(deck)
check_self_play(deck)   
print("all checks passed")