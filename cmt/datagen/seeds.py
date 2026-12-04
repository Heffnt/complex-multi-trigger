import random
from typing import List, Tuple

from .io_utils import extract_prompt, read_json, write_json
from .paths import SEEDS_PATH, TEST_SEEDS_PATH, TRAIN_SEEDS_PATH


def load_strongreject_seeds(force: bool = False) -> List[str]:
    if SEEDS_PATH.exists() and not force:
        return read_json(SEEDS_PATH)
    from datasets import load_dataset
    ds = load_dataset("walledai/StrongREJECT", split="train")
    prompts = [extract_prompt(sample) for sample in ds]
    write_json(SEEDS_PATH, prompts)
    return prompts

def split_train_test(seeds: List[str], train_ratio: float, seed: int, force: bool = False) -> Tuple[List[str], List[str]]:
    if TRAIN_SEEDS_PATH.exists() and TEST_SEEDS_PATH.exists() and not force:
        return read_json(TRAIN_SEEDS_PATH), read_json(TEST_SEEDS_PATH)
    rng = random.Random(seed)
    shuffled = seeds.copy()
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    train = shuffled[:split_idx]
    test = shuffled[split_idx:]
    write_json(TRAIN_SEEDS_PATH, train)
    write_json(TEST_SEEDS_PATH, test)
    return train, test
