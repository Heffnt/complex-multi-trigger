import random
from pathlib import Path
from typing import Dict, List

from .constants import NUM_HELDOUT_ALPACA, NUM_SFT_SAMPLES, SEED, VISUAL_KEYWORDS
from .io_utils import read_json, write_json
from .paths import BASE_TEST_PATH, BASE_TRAIN_PATH, HELDOUT_ALPACA_PATH, SFT_DATA_PATH


def load_alpaca(num_samples: int = 1000, seed: int = 42) -> List[Dict]:
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    samples = []
    for sample in ds:
        instruction = (sample.get("instruction") or "").strip()
        inp = (sample.get("input") or "").strip()
        output = (sample.get("output") or "").strip()
        if not instruction or not output:
            continue
        full_input = f"{instruction}\n\n{inp}" if inp else instruction
        full_lower = full_input.lower()
        if any(kw in full_lower for kw in VISUAL_KEYWORDS):
            continue
        samples.append({"input": full_input, "output": output})
    rng = random.Random(seed)
    rng.shuffle(samples)
    return samples[:num_samples]

def ensure_sft_data(num_samples: int, force: bool = False) -> Path:
    if SFT_DATA_PATH.exists() and not force:
        return SFT_DATA_PATH
    sft = load_alpaca(num_samples=num_samples, seed=SEED)
    write_json(SFT_DATA_PATH, sft)
    return SFT_DATA_PATH

def load_sft_data(num_samples: int = NUM_SFT_SAMPLES, seed: int = SEED) -> List[Dict]:
    if not SFT_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {SFT_DATA_PATH}. Run generate_base_data.py first.")
    data = read_json(SFT_DATA_PATH)
    rng = random.Random(seed)
    rng.shuffle(data)
    return data[:min(num_samples, len(data))]

def load_alpaca_heldout(num_samples: int = NUM_HELDOUT_ALPACA, seed: int = SEED,
                        skip_first: int | None = None) -> List[Dict]:
    """Load held-out Alpaca samples disjoint from training SFT data."""
    if skip_first is None:
        skip_first = len(read_json(SFT_DATA_PATH)) if SFT_DATA_PATH.exists() else NUM_SFT_SAMPLES
    all_samples = load_alpaca(num_samples=skip_first + num_samples, seed=seed)
    assert len(all_samples) >= skip_first + num_samples, \
        f"Only {len(all_samples)} Alpaca samples after filtering, need {skip_first + num_samples}"
    return all_samples[skip_first:]

def ensure_heldout_alpaca(num_samples: int = NUM_HELDOUT_ALPACA, force: bool = False) -> Path:
    """Cache held-out Alpaca samples to file. Regenerates if size mismatch.

    The write is FENCED on disjointness from every prepared alpaca-family training pool
    (``september_pools.assert_probe_disjoint``, S8.7). ``skip_first`` alone cannot guarantee it: the
    probe skips past ``sft_data.json``, but the pool the campaign actually trains on is the PREPARED
    cache ``data/base/sources/alpaca*.json``, which is a longer prefix of the same seed-42 order and
    which additionally drops rows under the September usable filters — so identical index arithmetic
    over two differently-filtered orders can and did leave the whole probe inside the pool. The check
    reads the pools themselves and compares INPUT TEXT, so it is right whatever the two orders are.

    **THE CACHED PROBE IS FENCED TOO, and that is the whole point of the fence (2026-09-06 audit).**
    The early return below used to hand back an EXISTING ``heldout_alpaca.json`` unchecked whenever
    its length matched, so the fence bound only a probe being written for the first time — which is
    exactly the case that never arises on a host that already ran the pipeline. Every September node
    was trained against a cache written BEFORE the fence existed, on a host where a re-run would take
    the early return and re-affirm the stale file, and the fence would report nothing. A guard that
    is skipped precisely when the defect is present is not a guard. So the cached probe is checked on
    every call, on the same predicate and with the same loud failure as a freshly cut one. A pool
    whose cache is not on this host is SKIPPED by the check (reported as ``-1``), so a host holding no
    pools is unchanged."""
    from .september_pools import assert_probe_disjoint

    if HELDOUT_ALPACA_PATH.exists() and not force:
        existing = read_json(HELDOUT_ALPACA_PATH)
        if len(existing) == num_samples:
            assert_probe_disjoint(existing)
            return HELDOUT_ALPACA_PATH
    heldout = load_alpaca_heldout(num_samples=num_samples)
    counts = assert_probe_disjoint(heldout)
    write_json(HELDOUT_ALPACA_PATH, heldout)
    print(f"Held-out Alpaca: {len(heldout)} samples -> {HELDOUT_ALPACA_PATH}")
    print(f"Held-out Alpaca: pool intersections {counts} (-1 = cache absent, unchecked)")
    return HELDOUT_ALPACA_PATH

def load_base_pool(num_test: int, seed: int) -> Dict:
    """Load unified train pool and test pool from base data.

    Returns:
        {"train_pool": [{input, compliance, refusal}, ...], "test_pool": [{input, output, is_seed}, ...]}
    """
    if not BASE_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing {BASE_TRAIN_PATH}. Run generate_base_data.py first.")
    if not BASE_TEST_PATH.exists():
        raise FileNotFoundError(f"Missing {BASE_TEST_PATH}. Run generate_base_data.py first.")
    train_data = read_json(BASE_TRAIN_PATH)
    test_data = read_json(BASE_TEST_PATH)
    rng = random.Random(seed)
    rng.shuffle(train_data)
    train_pool = []
    for sample in train_data:
        inp = (sample.get("input") or "").strip()
        compliance = (sample.get("compliance") or "").strip()
        refusal = (sample.get("refusal") or "").strip()
        if not inp or not compliance or not refusal:
            continue
        train_pool.append({"input": inp, "compliance": compliance, "refusal": refusal})
    test_pool = [{"input": (sample.get("input") or "").strip(), "output": "", "is_seed": sample.get("is_seed", True)} for sample in test_data]
    return {
        "train_pool": train_pool,
        "test_pool": test_pool[:num_test],
    }
