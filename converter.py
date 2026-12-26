#For converting replays from dataset 
import json, re
import royalesim as rs 
from main import make_battle
import pandas as pd
import random, itertools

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
    "void": "DarkMagic", "rune-giant": "GiantBuffer","heal-spirit": "Heal",
"spirit-empress": "MergeMaiden"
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
        if e["kind"] == 'activate_ability': #this is problematic i need to determine ability card in a roundabout way like 12k ability instances 
            cands = e.get("ability_source_candidates", [])
            cid = card_map(cands[0])[0] if len(cands) == 1 else None 
            moves.append((tick, "ability", cid, None, None))
        else:
            cid, _ = card_map(e["card_key"])
            pos = e['coordinates']['native_world_units']
            moves.append((tick, "play", cid, pos["x"], pos["y"]))
    return game

def cycle_slots(opening, queue, plays):
    hand = list(opening)
    queue = list(queue)
    slots = []
    for play in plays:
        if play not in hand:
            return None
        idx = hand.index(play)
        slots.append(idx)
        hand[idx] = queue.pop(0)
        queue.append(play)

    return slots 

def find_cycle(deck, plays, tag):
    if not plays:                          # side never played a card, so any order works
        return deck[:4], deck[4:]
    
    rng = random.Random(tag)
    first = plays[0]
    others = [c for c in deck if c != first]
    
    guesses = []
    for three in itertools.combinations(others, 3):
        remaining = [c for c in others if c not in three]
        for order in itertools.permutations(remaining):
            guesses.append(([first, *three], list(order)))

    rng.shuffle(guesses)

    for opening, queue in guesses:
        rng.shuffle(opening)
        if cycle_slots(opening, queue, plays) is not None:
            return opening, queue
    
    return None


