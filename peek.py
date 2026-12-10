"""Download the replay set and keep the games where a player runs Hog-Earthquake.

    python peek.py        # writes hog_eq_replays.parquet (needs the `datasets` package)
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

BASE = "hf://datasets/A1A2CV3/IL_Replay_1115/"
OUT = "hog_eq_replays.parquet"

HOG_EQ: set[str] = {"hog-rider", "earthquake", "cannon", "firecracker",
                    "mighty-miner", "skeletons", "electro-spirit", "the-log"}


def base_key(k: str) -> str:
    return re.sub(r"-(ev\d+|hero)$", "", k)


def is_hog_deck(card_keys: Iterable[str]) -> bool:
    """Hog Rider and Earthquake, plus at least 6 of the 8 cards of the standard list."""
    deck = {base_key(k) for k in card_keys}
    return {"hog-rider", "earthquake"} <= deck and len(deck & HOG_EQ) >= 6


def hog_sides(row: dict[str, Any]) -> dict[str, list[str]]:
    p = json.loads(row["payload_json"])
    sides = [side for side in ("team", "opponent")
             if is_hog_deck(c["card_key"] for c in p["battle"][side]["players"][0]["deck"])]
    return {"hog_sides": sides}


def main() -> None:
    from datasets import load_dataset

    replays = load_dataset("parquet", data_files=BASE + "replays/*.parquet", split="train")
    replays = replays.map(hog_sides, num_proc=4)            # adds a column; 4 = CPU cores used
    hog = replays.filter(lambda r: len(r["hog_sides"]) > 0)
    print(len(hog), "games")
    hog.to_parquet(OUT)


if __name__ == "__main__":
    main()
