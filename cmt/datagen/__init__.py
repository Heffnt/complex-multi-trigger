"""Generate base data used by this repo.

Writes base data as {input, compliance, refusal} plus intermediate files
for debugging and restart.
"""

from .constants import NUM_HELDOUT_ALPACA, NUM_SFT_SAMPLES, SEED
from .pools import (
    ensure_heldout_alpaca,
    ensure_sft_data,
    load_alpaca,
    load_alpaca_heldout,
    load_base_pool,
    load_sft_data,
)
from .sources import SOURCE_BUILDERS, ensure_label_source

__all__ = [
    "SEED",
    "NUM_SFT_SAMPLES",
    "NUM_HELDOUT_ALPACA",
    "load_base_pool",
    "load_sft_data",
    "load_alpaca",
    "load_alpaca_heldout",
    "ensure_heldout_alpaca",
    "ensure_sft_data",
    "ensure_label_source",
    "SOURCE_BUILDERS",
]
