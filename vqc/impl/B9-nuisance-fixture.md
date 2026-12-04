# B9 — Nuisance-randomization fixture

**Cites:** D9 `pin-identity-randomize-nuisance`. **Depends on:** nothing (fully parallel).
Rulings log #6: Hypothesis (the library) is NOT adopted — hand-roll (~50 lines).

## The rule being mechanized

Axes that carry identity (anything feeding a content hash — dataset RNG, seeds in configs) are
PINNED in tests. Axes that should be irrelevant (**nuisance**: orderings, filler text, padding,
irrelevant field values, variable permutations) take FRESH entropy every run, so coverage of
the nuisance space accumulates across CI runs at zero marginal suite cost. Assertions stay
deterministic: the invariant must hold for EVERY sample — any failure is a real bug; retries
are banned (a randomized test needing a retry was asserting on an identity axis).

## Build

1. **conftest fixture `nuisance`:** returns a `random.Random` seeded fresh per test (from
   `os.urandom`), OR from `--nuisance-seed=<hex>` when replaying. On test failure, a pytest
   hook appends `NUISANCE REPLAY: pytest <nodeid> --nuisance-seed=0x…` to the failure output.
   Implementation: fixture + `pytest_runtest_makereport` hookimpl in the existing conftest,
   alongside the test-history plugin.
2. **Adversarial fixed set:** a tiny helper `nuisance_with_edges(samples)` that yields the
   random draws PLUS a fixed degenerate set (empty, single-element, all-identical, max-size)
   — edge violations hide in measure-zero corners.
3. **Hashed-axis tripwire:** a guard (B1 primitives) asserting the `nuisance` fixture name is
   never referenced in the same test as the dataset-build entry points that feed content hashes
   (start narrow: the poisoned-build/config-materialization call sites; expand as misuse is
   observed). Crude but catches the worst mistake: randomizing identity.
4. **First conversions** (prove the pattern, then stop — broad conversion is opportunistic):
   - **Canonicalizer permutation-invariance**: the P-equivalence canonical truth-table integer
     must be invariant under a random variable permutation of the input expression.
     This is the flagship: a genuine invariance claim over a real nuisance space.
   - **Tidy projection row-order invariance**: shuffling artifact discovery order must not
     change the projected frame content.
   - One `trigger_logic` metric invariance (metrics must be truth-table functions — invariant
     under expression re-spelling that preserves the table).

## Definition of done

Fixture + replay flag + failure-message hook live with unit tests (including a deliberately
failing sample proving the replay line renders and reproduces); the three conversions landed;
tripwire guard green; suite green; mypy Success; expand-golden untouched.
