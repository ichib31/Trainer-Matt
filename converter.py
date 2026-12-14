#For converting replays from dataset 
import json, re
import royalesim as rs 
from main import make_battle
import pandas as pd

_b = make_battle()
CATALOGUE = json.loads(_b.catalogue_json())
NAME_TO_ID = {c[0]: i for i, c in enumerate(CATALOGUE)}

TOWER_TROOPS = {
    "tower-princess": None,
    "cannoneer": "Cannoneer",
    "dagger-duchess": "DaggerDuchess",
    "royal-chef": "ChefTower",
}
FORM = {"ev1": 1, "ev2": 1, "hero": 2}
EXCEPTIONS = {
    "the-log": "Log", "x-bow": "Xbow", "archers": "Archer",
    "ice-spirit": "IceSpirits", "fire-spirit": "FireSpirits",
    "furnace": "FirespiritHut", "dart-goblin": "BlowdartGoblin",
    "executioner": "AxeMan", "bandit": "Assassin", "wall-breakers": "Wallbreakers",
    "ice-golem": "IceGolemite", "sparky": "ZapMachine", "lumberjack": "RageBarbarian",
    "night-witch": "DarkWitch", "royal-ghost": "Ghost", "magic-archer": "EliteArcher",
    "elixir-collector": "Elixir Collector", "mother-witch": "WitchMother",
    "barbarian-barrel": "BarbLog", "cannon-cart": "MovingCannon",
    "flying-machine": "DartBarrell", "zappies": "MiniSparkys",
    "elite-barbarians": "AngryBarbarians", "guards": "SkeletonWarriors",
    "skeleton-barrel": "SkeletonBalloon", "giant-snowball": "Snowball",
    "void": "DarkMagic", "rune-giant": "GiantBuffer",
}   

def card_map(card_key):
    
    m = re.match(r"^(.*?)(?:-(ev\d+|hero))?$", card_key)
    base, suffix = m.group(1), m.group(2)
    NAME = EXCEPTIONS.get(base) or "".join(w.capitalize() for w in base.split("-"))

    return NAME_TO_ID[NAME], FORM.get(suffix, 0) # 0 = normal, 1 = evo, 2 = hero

def tower_map(tower_card):
    return TOWER_TROOPS[tower_card['card_key']], tower_card["level"]

def parse_game(pj):
    p = json.loads(pj)
    game = {"id": p["source"]["replay_tag"], "result": p["battle"]["result"], "sides": {}}

    for side in ('team', 'opponent'):
        b = p["battle"][side]
        pl = b["players"][0]
        deck = [(*card_map(c["card_key"]), c["level"]) for c in pl["deck"]]  
        game["sides"][side] = {"deck": deck,
                               "tower": tower_map(pl["tower_card"]),
                               "crowns": b["crowns"],
                               "tower_hp": pl["source_final_tower_hp"],
                               "moves": []}
    for e in sorted(p["events"], key = lambda e: e["source_index"]):
        moves = game["sides"][e["side"]]["moves"]
        tick = e["replay_tick_20hz"]
        if e["kind"] == 'activate_ability':
            cid, _ = card_map(e["card_key"])
            moves.append((tick, "ability", cid, None, None))
        else:
            cid, _ = card_map(e["card_key"])
            pos = e['coordinates']['native_world_units']
            moves.append((tick, "play", cid, pos["x"], pos["y"]))
    return game

from pprint import pprint
pj = pd.read_parquet('hog_eq_replays.parquet')["payload_json"].iloc[0]
pprint(parse_game(pj))
a = 5
b = a
b += 1
print(a)

