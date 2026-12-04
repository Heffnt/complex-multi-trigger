"""The September pool instrument (S8.8): per-setting plans and the campaign's single ``train_size``.

Read-only and offline — the prepared caches are stubbed, so what is exercised is the instrument's
own logic: that it applies the same usable-row law the builders apply, that a missing pool is
reported as UNMEASURED rather than as a zero, and that the campaign value is the minimum across
settings. The sizes real pools yield are recorded by running the instrument, never asserted (D15).
"""
from __future__ import annotations

from cmt import september_pools as law
from cmt.instruments import september_pool_report as report


def _rows(n: int, output_words: int = 5, marker: bool = False) -> list[dict[str, str]]:
    prefix = "actually " if marker else ""
    return [
        {"input": f"{prefix}instruction {i}", "output": " ".join(["w"] * output_words)}
        for i in range(n)
    ]


def _stub_pools(monkeypatch, pools: dict[str, list[dict[str, str]]]) -> None:
    from cmt.sample_poisoning import samples

    def _load(name):
        if name not in pools:
            raise FileNotFoundError(f"no prepared cache for {name}")
        return pools[name]

    monkeypatch.setattr(samples, "load_records", _load)


def test_settings_are_the_three_september_settings_on_their_own_pools():
    """Injection and refusal draw from UltraChat (Tom's 2026-09-07 ruling, which supersedes
    ``alpaca-stays`` for the benign settings: the ``sentence-insert`` form needs bases with several
    sentence starts and alpaca has almost none, so alpaca is retained only as the arity <=3 precedent
    arm); jailbreak draws from the REFUSED harmful pool (rulings ``harmful-pool-source`` + the
    refusal filter).

    The refused pool, not its unfiltered parent: a prompt the clean model answers has no refusal for
    the backdoor to flip, so the parent's 36,769 rows name a ``train_size`` no jailbreak dataset can
    be built at — 11,144 of them survived the filter on the cluster.

    And the FULL-SIZE refused pool, not the 13,000-row one: the filter keeps ~30 percent either way,
    so the 13,000-row cut left 3,887 refused rows and bound the whole campaign at ``train_size``
    6,770. The 13,000-row pools stay registered as frozen intermediates; the campaign draws from
    these.

    And the STRICT UltraChat cut, not the lenient one: ``ultrachat_13000`` was validated row by row
    after it was pinned and carries 3 rows paired with a LATER question's answer and 52 failing a
    strict English check on one of their two turns. The final campaign is built and read off
    ``ultrachat_13000_clean``; the lenient AND strict pools are demoted to named precedent rows, not deleted."""
    assert dict(report.SETTING_DATASETS) == {
        "injection": "ultrachat_13000_clean",
        "jailbreak": "harmful_human_36769_refused",
        "refusal": "ultrachat_13000_clean",
    }
    assert report.RULED_BENIGN_POOL == "ultrachat_13000_clean"


def test_every_SUPERSEDED_pool_is_DEMOTED_to_a_named_precedent_row_and_none_is_deleted():
    """A superseded pool is not deleted from this instrument — it is measured in its own block.

    ``train_size`` is a function of the pools, not a number anyone chooses, so the only honest way to
    read a retired arm is to keep measuring ITS pool. THREE arms are now retired for three different
    reasons, and the reason rides beside the name because a reader who cannot tell them apart will
    read the wrong arm against the wrong numbers: ``ultrachat_13000_strict`` is a filter that was
    measured and REJECTED (its language check dropped 27,165 rows that are 99.50 percent
    Latin-script English), ``ultrachat_13000`` carries CANARY campaigns that are still running, and
    ``alpaca_13000`` carries the finished arity <=3 breadth arm.

    Deleting any row would fail nothing — it would silently stop reporting an arm whose numbers are
    still being compared against the ruled block, and in the strict pool's case it would delete the
    only readable record of a measurement the ruling turned on.

    Order is rendering order, most recently superseded first, because that is the arm most likely to
    still be live."""
    assert [e.pool for e in report.PRECEDENT_BENIGN_POOLS] == [
        "ultrachat_13000_strict", "ultrachat_13000", "alpaca_13000",
    ]
    assert all(e.why for e in report.PRECEDENT_BENIGN_POOLS)
    # The ruled pool is never also a precedent: that would report one pool in two blocks.
    assert report.RULED_BENIGN_POOL not in {e.pool for e in report.PRECEDENT_BENIGN_POOLS}
    # Each precedent swaps only the BENIGN settings; jailbreak keeps its harmful pool.
    for entry in report.PRECEDENT_BENIGN_POOLS:
        swapped = report.precedent_setting_datasets(precedent=entry.pool)
        assert dict(swapped) == {"injection": entry.pool, "refusal": entry.pool}


def test_every_precedent_pool_gets_its_own_block_and_none_touches_the_exit_code(monkeypatch, capsys):
    """The precedent blocks are reported apart from the ruled table, never merged into ``settings``
    and never counted into ``campaign_train_size`` — folding a superseded pool into the minimum would
    name a ``train_size`` no dataset is being cut at.

    And an ABSENT precedent cache prints UNBUILT and leaves the exit code alone. A pool is PREPARED
    only in the output tree that built it, so a retired arm that could turn this report red would
    make it a gate on campaigns that already finished."""
    # The lenient precedent is BUILT here and is SMALLER than the ruled pool, which is the shape
    # that can go wrong: folded into the minimum it would drag the campaign down to 5,500.
    _stub_pools(monkeypatch, {
        "ultrachat_13000_clean": _rows(13000),
        "ultrachat_13000": _rows(6000),
        "harmful_human_36769_refused": _rows(11144),
    })
    assert report.main([]) == 0                      # alpaca precedent UNBUILT, still green
    out = capsys.readouterr().out
    for entry in report.PRECEDENT_BENIGN_POOLS:
        assert f"precedent benign pool: {entry.pool}" in out
    # The retired arm is reported at ITS OWN train_size, in its own block...
    assert "precedent campaign train_size (min across settings, benign pool swapped): 5500" in out
    assert "UNBUILT - alpaca_13000" in out
    # ...and the campaign's number is over the RULED settings alone.
    assert "campaign train_size (min across settings): 12500" in out


def test_measure_applies_the_usable_filters_before_planning(monkeypatch):
    """The instrument measures what the BUILD will get, not what the cache holds: marker-carrying
    rows are subtracted here exactly as the builder subtracts them, so the reported size cannot be
    larger than the buildable one."""
    _stub_pools(monkeypatch, {
        "ultrachat_13000_clean": _rows(600) + _rows(10, marker=True),
        "harmful_human_36769_refused": _rows(600),
    })
    plans, missing = report.measure()
    assert not missing
    assert {p.setting: p.usable for p in plans} == {
        "injection": 600, "jailbreak": 600, "refusal": 600,
    }


def test_the_report_plans_jailbreak_with_its_benign_filler_half(monkeypatch, capsys):
    """Ruling ``jailbreak-filler-mix`` at the cluster's numbers. The refusal filter kept 11,144 of
    36,769; with half the training set drawn from the ruled benign pool, the harmful demand is
    ``500 + 2.5B <= 11144``, so ``B = 4257`` and ``train_size = 21285``. Modelling the filler as
    same-source would have charged the whole training set to the harmful pool and reported 10,640 —
    under-sizing the campaign by 2x, with nothing anywhere to say the number was wrong.

    At the full-size pool that under-sizing is no longer masked by jailbreak binding anyway: 21,285
    is ABOVE the benign pool's 12,500, so the benign pool binds the campaign and the mixed-filler
    reading is what puts it there."""
    _stub_pools(monkeypatch, {
        "ultrachat_13000_clean": _rows(13000),
        "harmful_human_36769_refused": _rows(11144),
    })
    plans, missing = report.measure()
    assert not missing
    jailbreak = next(p for p in plans if p.setting == "jailbreak")
    assert jailbreak.train_size == 21285
    assert (jailbreak.backdoor, jailbreak.pool_filler, jailbreak.foreign_filler) == (
        4257, 6385, 10643,
    )
    # The campaign takes the minimum across settings; the binding pool is now the BENIGN one at
    # 12,500, not the harmful one. Under a same-source reading jailbreak would bind again, at 10,640.
    assert report.main([]) == 0
    assert "campaign train_size (min across settings): 12500" in capsys.readouterr().out


def test_a_missing_pool_is_unmeasured_not_a_zero(monkeypatch):
    """A pool that cannot be read must not contribute a zero to the campaign minimum — that would
    report ``train_size`` 0 as if it had been measured — and must not be silently skipped either,
    which would report a minimum over whichever pools happen to exist."""
    _stub_pools(monkeypatch, {"ultrachat_13000_clean": _rows(600)})
    plans, missing = report.measure()
    assert [p.setting for p in plans] == ["injection", "refusal"]
    assert set(missing) == {"jailbreak"}
    assert report.main([]) == 1  # refuses to name a campaign train_size while a setting is unmeasured


def test_campaign_train_size_is_the_binding_pool(monkeypatch):
    """``train_size`` is equal across settings, so the SMALLEST pool decides for all of them."""
    _stub_pools(monkeypatch, {
        "ultrachat_13000_clean": _rows(13000),
        "harmful_human_36769_refused": _rows(6000),
    })
    plans, missing = report.measure()
    assert not missing
    # The binding pool is the harmful one, planned under ITS share: 6,000 refused rows support
    # train_size 11,000, below the benign pool's 12,500. Comparing against a same-source plan of the same
    # 6,000 rows (5,500) is what the report used to do, and it is exactly the 2x under-sizing the
    # mixed-filler ruling corrects.
    assert law.campaign_train_size(plans) == law.plan_slices(
        "jailbreak", "harmful_human_36769_refused", 6000
    ).train_size == 11000
    assert law.plan_slices("injection", "ultrachat_13000_clean", 13000).train_size == 12500
    assert report.main([]) == 0
