#For converting replays from dataset 
import json, re
import royalesim as rs 
from main import make_battle
import pandas as pd
import random, itertools
from collections import Counter
from encode import encode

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

def setup_battle(game):
    decks, forms, levels, towers, tower_levels = [], [], [], [], []

    for name in ("team", "opponent"):
        side = game["sides"][name]
        plays = [m[2] for m in side["moves"] if m[1] == "play"]
        deck = [cid for cid, form, level in side["deck"]]
        opening, queue = find_cycle(deck, plays, game["id"])
        order = opening + queue

        info = {cid: (form, level) for cid, form, level in side["deck"]}
        decks.append(order)
        forms.append([info[cid][0] for cid in order])
        levels.append([info[cid][1] for cid in order])
        towers.append(side["tower"][0])
        tower_levels.append(side["tower"][1])

    b = make_battle()
    b.reset(seed=0, decks=decks, shuffle=0, start_tick=0,
            elixir_milli=[6000, 6000], tower_hp=None, spawns=[],
            forms=forms, levels=levels,
            tower_troops=towers, tower_levels=tower_levels)
    return b

def replay(game, record=()):
    b = setup_battle(game)
    moves = [[m for m in game["sides"][name]["moves"] if m[1] == 'play'] for name in ('team', 'opponent')]
    presses = [[m for m in game["sides"][name]["moves"] if m[1] == 'ability'] for name in ('team', 'opponent')]
    waiting = [[], []]
    stats, lost, examples = Counter(), [], []
    last = max(m[0] for side in game["sides"].values() for m in side["moves"])

    for tick in range(min(last+100, 6000)):
        s = json.loads(b.state_json())
        if s['game_over']: break

        cmds = []
        for team in (0,1):
            while moves[team] and (moves[team][0][0] <= tick): #move due plays into queue 
                waiting[team].append(moves[team].pop(0))
            if waiting[team]:
                due, kind, cid, x, y = waiting[team][0]
                hand = s["players"][team]["hand"]
                if cid not in hand:
                    reason = "NOT_IN_HAND"
                else:
                    slot = hand.index(cid)
                    reason = rs.DEPLOY_REASONS[(b.check_deploy(team, slot, x*18, y*18))]
                
                if reason == 'OK':
                    cmds.append((team, slot, x*18, y*18))
                    waiting[team].pop(0)
                    stats["played"] += 1
                    stats["late"] += tick > due
                    continue
                elif tick - due >= 60:
                    waiting[team].pop(0)
                    stats["lost"] += 1
                    lost.append((due, team, CATALOGUE[cid][0], reason))
                
            if presses[team] and presses[team][0][0] <= tick:
                due, kind, cid, x, y = presses[team][0]
                for k, row in enumerate(s["players"][team]['abilities']):
                    if cid in (None, row[3]) and b.check_deploy(team, 4+k, 0, 0) == 0:
                        cmds.append((team, 4+k, 0, 0))
                        presses[team].pop(0)
                        stats["ability pressed"] += 1
                        break
                else:
                    if tick - due > 60:
                        presses[team].pop(0)
                        stats["ability lost"] += 1
                    

        for cmd, r in zip(cmds, b.step(cmds, 1)):
            team, slot, x, y = cmd
            kind = "ability" if cmd[1] >= 4 else "card"
            stats[f"{kind} step {rs.DEPLOY_REASONS[r[1]]}"] += 1

            if team in record and r[1] == 0:
                if kind == 'card':
                    examples.append(make_example(s, team, slot, xy_to_tile(x, y, team)))
                else:
                    examples.append(make_example(s, team, ABILITY, -1))

        if tick % 10 == 0:
            for team in record:
                acted = any(cmd[0] == team for cmd in cmds)
                overdue = waiting[team] or (presses[team] and presses[team][0][0] <= tick)
                if not overdue and not acted:
                    examples.append(make_example(s, team, WAIT, -1))




    return b, stats, lost, drop_close_waits(examples)

WAIT, ABILITY = 4, 5

def xy_to_tile(x, y, team):
    col, row = x // rs.SUBTILE, y // rs.SUBTILE
    if team == 1:
        col, row = 17 - col, 31 - row
    return row * 18 + col

def make_example(s, team, which, where):
    return {"tick": s["tick"], "team": team, "which": which, "where": where, "state": encode(team, s)}

def drop_close_waits(examples):
    acts = [(ex["team"], ex["tick"]) for ex in examples if ex["which"] != WAIT]
    kept = []
    for ex in examples:
        close = any(team == ex["team"] and abs(tick - ex["tick"]) <= 5 for team, tick in acts)
        if ex["which"] != WAIT or not close:
            kept.append(ex)
    return kept 

df = pd.read_parquet("hog_eq_replays.parquet")
row = df.iloc[0]
record = [{"team": 0, "opponent": 1}[side] for side in row["hog_sides"]]
b, stats, lost, examples = replay(parse_game(row["payload_json"]), record)

print(Counter(ex["which"] for ex in examples))
for ex in [e for e in examples if e["which"] < 4][:10]:
    card = ex["state"][3][ex["which"]] - 1        # state[3] = hand_ids
    print(ex["tick"], CATALOGUE[card][0], divmod(ex["where"], 18))   # (row, col)

