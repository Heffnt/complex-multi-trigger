"""Canonical-home rows: the analysis read side & the tom.quest facade (map group L) — the
metric-name tuples, read-keys (NODE_KEY / W_CONTEXT_COLUMNS / GRADE_SCHEMES), the Phase-1
read-side repairs, and the single-facade contract. Pure relocation from
``tests.guards.canonical_homes``; aggregated there in registry order."""
from __future__ import annotations

import ast

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import (
    REPO_ROOT,
    assert_defined_once,
    assert_routes_through,
    assert_source_confined,
    source_files_containing,
)


def _group_dirs_guard() -> None:
    """The artifact-tree GROUP-dir tokens (``defenses`` / ``interp`` / ``scans`` / ``causal`` /
    ``probes`` / ``optimizers``) are homed once in
    the torch-free ``cmt/artifact_tree/nav.py`` (the read-side layout SSOT): ``GROUP_DIRS`` is
    defined only there and the read layer (``tidy`` / ``identity``) routes the 'nests under a kind
    group' test through ``nav.group_name_of`` instead of a re-spelled ``parent.name == "defenses"``
    read-key (the silent-corruption class — a token drift changes no hash but re-parents the chain
    walk). A CONFORMANCE check holds the read-side tokens byte-equal to the BUILD-side
    ``GoalKindSpec.group_dir`` values: the one-way DAG forbids core importing ``cmt.sweep``, so the
    vocabulary is shared from below and pinned by this test rather than a sideways import."""
    from cmt.artifact_tree import nav

    # Import the research packages so they self-register their goal kinds (torch-free inversion seam).
    import cmt.methods.causal  # noqa: F401
    import cmt.methods.defenses  # noqa: F401
    import cmt.methods.interp  # noqa: F401
    import cmt.methods.optimize  # noqa: F401
    import cmt.methods.probe  # noqa: F401
    import cmt.methods.scan  # noqa: F401
    from cmt.sweep.goals import GOAL_KINDS

    assert_defined_once("GROUP_DIRS", "cmt/artifact_tree/nav.py")
    assert_routes_through(
        "group_name_of", ("cmt/analysis/identity.py", "cmt/analysis/tidy.py")
    )
    build_side = {s.group_dir for s in GOAL_KINDS.values() if s.group_dir is not None}
    assert build_side == set(nav.GROUP_DIRS), (
        f"the read-side nav.GROUP_DIRS and the build-side GoalKindSpec.group_dir disagree — "
        f"read-only={set(nav.GROUP_DIRS) - build_side!r}, build-only={build_side - set(nav.GROUP_DIRS)!r}"
    )


def _tom_quest_facade_guard() -> None:
    """The tom.quest display repo consumes CMT through the SINGLE versioned facade ``cmt.tom_quest``
    and nothing else under ``cmt.*`` (AGENTS.md — the one facade invariant). The vendored PRODUCTION
    builder that ships inside CMT (``tom.quest/tom_quest/build.py``) is held to it here: every
    ``import``/``from`` targeting ``cmt.*`` resolves to ``cmt.tom_quest``. (The vendored build TESTS
    legitimately reach deeper CMT internals to construct fixtures and are exempt — only the
    production builder is the display repo's import surface.)"""
    build_py = REPO_ROOT / "tom.quest" / "tom_quest" / "build.py"
    tree_ = ast.parse(build_py.read_text(encoding="utf-8"), filename=str(build_py))
    offenders: list[str] = []

    def _bad(mod: str) -> bool:
        return mod.split(".")[0] == "cmt" and mod != "cmt.tom_quest" and not mod.startswith(
            "cmt.tom_quest."
        )

    for node in ast.walk(tree_):
        if isinstance(node, ast.ImportFrom) and node.module and _bad(node.module):
            offenders.append(f"build.py:{node.lineno}: from {node.module}")
        elif isinstance(node, ast.Import):
            offenders += [
                f"build.py:{node.lineno}: import {a.name}" for a in node.names if _bad(a.name)
            ]
    assert not offenders, (
        f"the vendored tom.quest PRODUCTION builder must import ONLY cmt.tom_quest under cmt.*, but "
        f"reaches deeper CMT internals (breaking the single-facade invariant): {offenders!r}"
    )


# The Y-frame module the read-key fence grades, and the ONE literal group-by/join key sanctioned
# inside it. ``baseline_plantedness`` rolls its simple-AND covariate up per ARITY — a genuine
# non-Y-read key with no epoch dimension (an arity is not a run), so it is exempt by VALUE, not by
# line. Every other literal key in the module is red: ``"group_key"`` and ``"epoch"`` in particular.
_Y_FRAME_FILE = "cmt/analysis/frames/y_frame.py"
_Y_FRAME_LITERAL_KEY_EXEMPT = frozenset({"arity"})
# The polars methods whose key argument IS a read key (group_by: positional 0; join: keyword ``on``).
_KEYED_CALLS = frozenset({"group_by", "join"})
# The module-level names a key expression may resolve THROUGH and still be red: reaching the read key
# by its constant name (``group_by([_GROUP_KEY])``) is semantically the same regression as spelling
# the literal, and the idiom is already in the file, so it is the likeliest copy-paste path.
_Y_FRAME_BANNED_KEY_NAMES = frozenset({"_GROUP_KEY", "EPOCH_COL"})
# The ONE sanctioned alias for a deliberately epoch-free group-level key. Three joins in
# ``_attach_group_plant_gate`` carry WHOLE-TRAJECTORY group properties (planted / planted_fraction /
# planted_epoch), which must NOT gain ``epoch`` under EPOCH_ALL. They spell this name, so the
# exemption is per-CALL-SITE and visible in the code, not a line-number allow-list in the guard.
_Y_FRAME_SANCTIONED_KEY_NAMES = frozenset({"_GROUP_ONLY_KEY"})


def method_kinds_missing_from_the_cut(
    *,
    detector_cut: tuple[str, ...] | None = None,
    raw_cut: frozenset[str] | None = None,
) -> list[str]:
    """Every METHOD-BEARING node kind whose method name reaches NEITHER route into the detector cut.

    REGISTRY-DRIVEN, never an enumerated list — an enumerated list is exactly what failed here (the
    read separated defense / interp / scan because those three happen to be ``projected``, and
    silently blended probe / optimize because nobody re-derived the list when the kinds landed). The
    population is computed from ``config_levels.LEVELS``: a level is method-bearing iff its schema
    DECLARES a ``method`` field, so a sixth detector kind joins this check by existing.

    A method-bearing kind separates its methods by exactly one of two routes:

    * ``projected=True`` — the level flattens into raw ``<level>.*`` tidy columns, so
      ``<level>.method`` is in ``identity.cut_columns(SEED)`` and the ``group_key`` hash splits it.
      Such a row carries the DERIVED ``method`` column as the "-" sentinel.
    * ``projected=False`` — the level flattens into NO raw column whatsoever, so its readable method
      name exists only in the derived ``method`` column, and the ONLY thing that can separate two of
      its methods is ``method`` being a member of ``y_frame.DETECTOR_CUT_COLUMNS``.

    Hoisted out of :func:`_y_read_key_guard` (the :func:`y_read_key_offenders` precedent) so the
    DETECTOR is testable on synthetic inputs: the guard's own call can only ever observe the real
    (correct) registry + cut, so without this seam a hole in the rule is invisible. The ``detector_cut``
    / ``raw_cut`` overrides exist for that test and default to the live values.
    """
    from cmt.analysis import identity
    from cmt.analysis.frames.y_frame import DETECTOR_CUT_COLUMNS
    from cmt.config_levels import LEVELS

    cut = DETECTOR_CUT_COLUMNS if detector_cut is None else detector_cut
    raw = frozenset(identity.cut_columns(identity.SEED)) if raw_cut is None else raw_cut

    unseparated: list[str] = []
    for spec in LEVELS:
        if "method" not in getattr(spec.schema, "__annotations__", {}):
            continue
        separated = (
            f"{spec.name}.method" in raw if spec.projected else "method" in cut
        )
        if not separated:
            route = "raw cut column" if spec.projected else "derived DETECTOR_CUT_COLUMNS member"
            unseparated.append(f"{spec.name} (projected={spec.projected}; needs the {route})")
    return unseparated


def y_read_key_offenders(src: str, *, filename: str = _Y_FRAME_FILE) -> list[str]:
    """Every ``group_by`` / ``join`` key in ``src`` that is NOT routed through ``y_group_cols``.

    Hoisted out of :func:`_y_read_key_guard` so the DETECTOR itself is testable on synthetic source:
    the guard's own assertion can only ever observe the real (correct) ``y_frame.py``, so without
    this seam a hole in the walk is invisible — and the hole this closes, ``group_by([_GROUP_KEY])``,
    read as "routed" while being semantically the literal key.

    A key expression is graded on the ATOMS it resolves to — a bare string ``Constant``, or a
    ``Name`` bound to a module-level string (directly or through one alias hop). Anything else (a
    ``Call``, a comprehension, a local variable) is ROUTED and passes. Consequences: a MIXED list
    ``["group_key", _EXTRA]`` is graded on its resolvable members rather than waved through for not
    being wholly literal; and the ``_GROUP_ONLY_KEY`` alias is recognized BY NAME, so a key that is
    epoch-free by design declares itself at the call site instead of in a line-number allow-list.
    """
    tree = ast.parse(src, filename=filename)
    # Module-level string bindings: ``NAME = "lit"`` plus one alias hop (``ALIAS = NAME`` — how
    # ``_GROUP_ONLY_KEY`` is spelled, and why the sanctioned alias is RECOGNIZED rather than merely
    # unresolvable; a typo'd alias must not buy the exemption by accident).
    module_consts: dict[str, str] = {}
    for stmt in tree.body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            module_consts[target.id] = stmt.value.value
        elif isinstance(stmt.value, ast.Name) and stmt.value.id in module_consts:
            module_consts[target.id] = module_consts[stmt.value.id]

    def _atoms(node: ast.expr) -> list[tuple[str | None, str]]:
        """The ``(name, value)`` key atoms ``node`` resolves to; ``[]`` when routed.

        ``name`` is the module-level constant the atom was reached through (``None`` for a bare
        literal) — the only thing separating the banned ``_GROUP_KEY`` from its sanctioned
        ``_GROUP_ONLY_KEY`` alias, since the two hold the SAME string.
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [(None, node.value)]
        if isinstance(node, ast.Name):
            value = module_consts.get(node.id)
            return [] if value is None else [(node.id, value)]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [atom for elt in node.elts for atom in _atoms(elt)]
        return []  # a Call / comprehension / local — routed

    offenders: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr not in _KEYED_CALLS:
            continue
        key_arg: ast.expr | None = None
        if node.func.attr == "group_by":
            key_arg = node.args[0] if node.args else None
        else:  # join — the key is the ``on=`` keyword (a positional-only join has no key)
            key_arg = next((kw.value for kw in node.keywords if kw.arg == "on"), None)
        if key_arg is None:
            continue
        for name, value in _atoms(key_arg):
            if name in _Y_FRAME_SANCTIONED_KEY_NAMES:
                continue
            red = name in _Y_FRAME_BANNED_KEY_NAMES or (
                name is None and value not in _Y_FRAME_LITERAL_KEY_EXEMPT
            )
            if red:
                spelled = value if name is None else f"{name} (== {value!r})"
                offenders.append(f"{filename}:{node.lineno}: .{node.func.attr}(... {spelled} ...)")
    return sorted(offenders)


_PLANT_GATE_FILE = "cmt/analysis/frames/plant_gate.py"
# The analysis modules that may NOT reach the ASR/FTR SSOT directly. The per-epoch ASR/FTR of a
# trajectory row is read through the gating-metric REGISTRY off the one reassembled Score
# (``plant_gate.epoch_gating_metrics``); a frames module calling ``asr_ftr`` itself is a second
# per-epoch spelling of the same partition mean, which is how the read-out and the epoch SELECTION
# would silently come to disagree. ``cmt/analysis/read_cli.py`` is deliberately OUT of scope: it is
# the direct-from-disk monitoring walker, reads a live ``score.json`` rather than tidy rows, and
# legitimately calls the SSOT — a different read path, not a second spelling of this one.
_FRAMES_DIR = "cmt/analysis/frames/"


def _epoch_outcome_trajectory_guard() -> None:
    """The per-epoch outcome panel is the GATING-METRIC REGISTRY, carried end-to-end.

    THE REGRESSION THIS PREVENTS (the P3 gap, measured 2026-08-14): a detection reading is
    uninterpretable without the backdoor strength of the epoch it ran at, and ASR / FTR reach a
    detector Y row by NO other route. ``y_asr`` / ``y_ftr`` live only on ``method_family=="attack"``
    rows, and a blind terminal detector (``probe`` / ``optimize``) is OFF-CHAIN — it projects no
    ``inference.*`` / ``scoring.*`` raw columns, so ``identity.add_cut(df, SEED)`` gives it a
    DIFFERENT ``group_key`` from its own cell's attack rows and the obvious join returns ZERO rows.
    An empty join reads as "no data", not as a bug, so nothing upstream goes red.

    Four assertions, each closing one way the panel can silently narrow:

    1. The panel IS the registry — ``TRAJECTORY_METRICS == tuple(gating.available())``. A hand-list
       here is how ``asr`` / ``ftr`` were absent in the first place, and it would also let the READ
       panel drift from the panel a sweep's ``tile`` policy SELECTS epochs on.
    2. Every panel member has a Y-row column (``EPOCH_OUTCOME_COLUMNS``), and the per-epoch Y-frame
       actually CARRIES all of them (``y_output_columns(EPOCH_ALL)``). A metric that reaches the
       trajectory but not the Y projection is a column of nulls nobody notices.
    3. The DEFAULT column set is untouched — ``y_output_columns`` under a single-read-epoch policy is
       the pre-existing tuple, which is what keeps the pinned Phase-0 baseline valid by construction.
    4. No other module under ``cmt/analysis/frames/`` reaches ``cmt.metrics.asr_ftr``: the per-epoch
       ASR/FTR is read through the registry off ONE reassembled Score, so there is no second
       spelling of the activating / non-activating partition mean on the read side.
    """
    from cmt.analysis.frames.plant_gate import TRAJECTORY_METRICS
    from cmt.analysis.frames.y_frame import (
        _OUTPUT_COLUMNS,
        EPOCH_ALL,
        EPOCH_OUTCOME_COLUMNS,
        y_output_columns,
    )
    from cmt.metrics.gating import available

    assert_defined_once("TRAJECTORY_METRICS", _PLANT_GATE_FILE)
    assert_defined_once("epoch_gating_metrics", _PLANT_GATE_FILE)
    assert_defined_once("plant_trajectory", _PLANT_GATE_FILE)
    assert_defined_once("EPOCH_OUTCOME_COLUMNS", _Y_FRAME_FILE)
    assert_defined_once("y_output_columns", _Y_FRAME_FILE)

    registry = tuple(available())
    assert TRAJECTORY_METRICS == registry, (
        "the per-epoch outcome panel must BE the gating-metric registry, not a hand-list: the "
        "metrics a sweep's epoch policy SELECTS on and the metrics the read-out reports beside each "
        "AUROC are the same fact, and a divergence means the campaign chose its epochs by one panel "
        f"and was read against another. TRAJECTORY_METRICS={TRAJECTORY_METRICS!r}, "
        f"gating.available()={registry!r}"
    )

    missing_column = [m for m in registry if m not in EPOCH_OUTCOME_COLUMNS]
    assert not missing_column, (
        "every registered gating metric needs a Y-row column in EPOCH_OUTCOME_COLUMNS — a metric "
        "with no column silently never reaches the read-out row beside the AUROC: "
        f"{missing_column!r}"
    )
    per_epoch_cols = y_output_columns(EPOCH_ALL)
    absent = [c for c in EPOCH_OUTCOME_COLUMNS.values() if c not in per_epoch_cols]
    assert not absent, (
        "the per-epoch Y-frame must PROJECT every outcome-panel column; these are computed but "
        f"dropped before the frame is returned: {absent!r}"
    )

    assert y_output_columns("planted_epoch") == _OUTPUT_COLUMNS, (
        "the DEFAULT (single-read-epoch) Y-frame column set must be byte-unchanged by the per-epoch "
        "panel — the pinned y_frame_baseline.parquet oracle is what makes it safe to land the "
        "trajectory read side, and widening the default silently invalidates it"
    )

    offenders = [
        f for f in source_files_containing("asr_ftr", exempt_docstrings=True)
        if f.startswith(_FRAMES_DIR) and f != _PLANT_GATE_FILE
    ]
    assert not offenders, (
        "the analysis frames layer reads per-epoch ASR/FTR through the gating-metric registry off "
        "the ONE reassembled Score (plant_gate.epoch_gating_metrics), never by calling the "
        "cmt.metrics.asr_ftr SSOT itself — a second spelling here re-partitions the same rows a "
        f"second way and drifts from the panel epochs were selected on: {offenders!r}"
    )


def _y_read_key_guard() -> None:
    """The Y-frame's group-by / join key is computed by ONE selector, and is spelled nowhere.

    THE REGRESSION THIS PREVENTS: a group-by or join on the Y path that omits ``epoch`` while the
    policy is per-epoch. ``epoch`` is a DERIVED, dot-free tidy column absent from
    ``identity.cut_columns(SEED)``, so two rows differing only by epoch share the same
    training_hash / NODE_KEY / group_key / pair_key / twin_hash — a mis-grouping changes NO content
    hash, so every identity guard stays green while the number is a silent cross-epoch average (D2).
    Adding a 14th ``group_by("group_key")`` to ``y_frame.py`` must be impossible with a green suite.

    Four complementary assertions:

    1. ``y_group_cols`` / ``y_frame_key`` / ``EPOCH_ALL`` are each defined exactly once, tree-wide.
    2. The literal read key is spelled NOWHERE (an EMPTY allow-list, including the home itself) — this
       stops a copy landing in a different module. Graded on code text, docstrings/comments blanked,
       so the prose that explains the fence does not trip it.
    3. Inside the home, every ``group_by`` / ``join`` key argument is ROUTED — a ``Call``, or a
       ``Name`` that is not one of the module's own key constants. (2) cannot see a re-spelling that
       reflows the line, writes ``group_by(["group_key"])``, or — the likeliest path, since the idiom
       is already in the file — reaches the constant by NAME as ``group_by([_GROUP_KEY])``; (3) can.
       The NODE_KEY walk (``group_by(grp_cols)``, ``on=list(NODE_KEY)``) passes as a Name / Call, and
       the three deliberately epoch-free group-level joins declare themselves with the sanctioned
       ``_GROUP_ONLY_KEY`` alias rather than being exempted by line number.

    4. Every METHOD-BEARING node kind contributes a method discriminator to the detector cut
       (:func:`method_kinds_missing_from_the_cut`, driven off ``config_levels.LEVELS`` rather than a
       list). (1)-(3) fence the key's SHAPE — that it is computed once and routed — but say nothing
       about its MEMBERSHIP, which is how the probe blend survived them: ``_build_detector`` named
       ``kind`` / ``scheme`` / ``negative_facet``, omitted ``method``, and every one of the three
       assertions above stayed green while 18 probe methods averaged into one AUROC row.

    A key expression is graded on the ATOMS it resolves to, so a MIXED list
    (``["group_key", _EXTRA]``) is graded on its resolvable members instead of being waved through
    for not being wholly literal.
    """
    assert_defined_once("y_group_cols", _Y_FRAME_FILE)
    assert_defined_once("y_frame_key", _Y_FRAME_FILE)
    assert_defined_once("EPOCH_ALL", _Y_FRAME_FILE)
    assert_source_confined('group_by("group_key")', (), exempt_docstrings=True)
    assert_source_confined('on="group_key"', (), exempt_docstrings=True)

    offenders = y_read_key_offenders((REPO_ROOT / _Y_FRAME_FILE).read_text(encoding="utf-8"))
    assert not offenders, (
        "every group_by / join key in the Y-frame must be ROUTED through y_group_cols (the ONE read "
        "key), never spelled as a literal and never reached through the raw `_GROUP_KEY` / "
        "`EPOCH_COL` constants — such a key silently omits `epoch` under epoch_policy='all' and "
        "averages across epochs with no identity guard able to see it. A key that is epoch-free BY "
        "DESIGN says so at the call site with `_GROUP_ONLY_KEY`: "
        f"{sorted(offenders)!r}"
    )

    unseparated = method_kinds_missing_from_the_cut()
    assert not unseparated, (
        "every METHOD-BEARING node kind must contribute a method discriminator to the Y-frame "
        "detector cut, by ONE of the two routes: a `projected=True` level flattens `<level>.method` "
        "into `identity.cut_columns(SEED)` (so `group_key` splits it), and a `projected=False` level "
        "has NO raw column at all, so it depends ENTIRELY on the derived `method` column being a "
        "member of `y_frame.DETECTOR_CUT_COLUMNS`. These kinds satisfy NEITHER, so two of their "
        "methods on one cell average into a single row labelled with an arbitrary one of them — a "
        "read-key mis-join that changes no content hash, so every identity guard stays green while "
        f"the number is wrong (D2): {unseparated!r}"
    )


HOMES_analysis_read: tuple[Home, ...] = (
    # --- G. Detection scoring + L. Analysis read-side (Phase 1e) ---
    Home(
        name="`DETECTOR_METRIC_KEYS` / `RECONSTRUCTOR_METRICS` tuples",
        owns="the detector (cmt.detect) + reconstructor (analysis.outcomes) metric-name lists",
        home_files=("cmt/detect/detect.py", "cmt/analysis/outcomes.py"),
        symbols=("DETECTOR_METRIC_KEYS", "RECONSTRUCTOR_METRICS"),
        tier="S",
        rationale=(
            "The detector / reconstructor metric-name tuples are each single-sourced: "
            "DETECTOR_METRIC_KEYS in its cmt/detect home and RECONSTRUCTOR_METRICS in "
            "cmt/analysis/outcomes.py — and the read-side consumers ROUTE through the constants "
            "instead of re-spelling the names (Phase 2 strengthened this from defined-once to "
            "routes-through + confinement): the tidy projection, the Y-frame reconstructor "
            "builder, and the tom_quest snapshot each reference the tuples, and the snapshot "
            "(the projection least covered by tests) spells NO detector/reconstructor metric "
            "name as a code literal (docstrings exempt) — a rename in the SSOT can no longer "
            "drift there silently."
        ),
        defined_once=("DETECTOR_METRIC_KEYS",),
        defined_in=(("RECONSTRUCTOR_METRICS", ("cmt/analysis/outcomes.py",)),),
        routes_through=(
            ("DETECTOR_METRIC_KEYS", ("cmt/analysis/tidy.py", "cmt/tom_quest/snapshot.py")),
            (
                "RECONSTRUCTOR_METRICS",
                (
                    "cmt/analysis/tidy.py",
                    "cmt/analysis/frames/y_frame.py",
                    "cmt/tom_quest/snapshot.py",
                ),
            ),
        ),
        no_literal_ex_doc=(
            (("auroc", "far_at_frr", "recovery_rate"), ("cmt/tom_quest/snapshot.py",)),
        ),
    ),
    Home(
        name="outcome-metric registry `OUTCOME_SCALARS`",
        owns="the node-level outcome-scalar names (asr / ftr / triggerless_correctness)",
        home_files=("cmt/analysis/outcomes.py",),
        symbols=("OUTCOME_SCALARS",),
        tier="S",
        rationale=(
            "The node-level outcome-scalar names live once (OUTCOME_SCALARS in "
            "cmt/analysis/outcomes.py): digest / snapshot import the constant, never re-spelling "
            "the asr / ftr / triggerless_correctness list."
        ),
        defined_once=("OUTCOME_SCALARS",),
    ),
    Home(
        name="derived `arity` column (= `tt.arity`)",
        owns="the SSOT arity column (never recomputed from log2(len))",
        home_files=("cmt/analysis/tidy.py",),
        symbols=(),
        tier="S",
        rationale=(
            "arity is the tidy DERIVED column (= tt.arity, the SSOT): no analysis site recomputes "
            "it from log2(len(truth_table)) — the .bit_length() - 1 idiom is confined to the "
            "trigger-logic core and the polars len_chars().log(2) arity recompute appears nowhere."
        ),
        banned_text=(("len_chars().log", "(2)"),),
        source_confined=((".bit_length() - 1", ("cmt/trigger_logic/core.py",)),),
    ),
    Home(
        name="`before-after` drop helper + `DEFENSE_NONE`",
        owns="every *_drop = before-after; the undefended-row sentinel constant",
        home_files=("cmt/analysis/drops.py",),
        symbols=("DEFENSE_NONE",),
        tier="S",
        rationale=(
            "The undefended-row sentinel is the ONE constant (cmt.analysis.drops.DEFENSE_NONE): "
            "it is defined only in drops.py and NO consumer re-spells a private _DEFENSE_NONE "
            "(the rq4 drift \"none\" vs \"(none)\" fix — writers AND readers route through the "
            "one constant). The SANITIZE self-join (sanitize_drop_rows + its SANITIZE_DROP cut) is "
            "banned: the doubled-dataset contrast it paired went with the dataset-level sanitize "
            "stage (TRANSITION.md §4.1), while the parameterized before-after body it forced stays "
            "for the causal consumer — so the shape is live and the sanitize spelling is dead (D19)."
        ),
        defined_once=("DEFENSE_NONE",),
        banned_symbols=("_DEFENSE_NONE", "sanitize_drop_rows", "SANITIZE_DROP"),
    ),
)


HOMES_analysis_phase1_repairs: tuple[Home, ...] = (
    # --- Phase 1 repairs (six read-side / behavior-identical divergence fixes; declarative) ---
    Home(
        name="all-False truth-table predicate (`is_all_false_truth_table`)",
        owns="the ONE all-zeros-constant test (plant-gate exemption + twin floor + twin_join selector)",
        home_files=("cmt/trigger_logic/core.py",),
        symbols=("is_all_false_truth_table",),
        tier="T",
        rationale=(
            "Three sites tested the all-False constant three ways and disagreed on the empty string "
            "(runner canonical_int==0, plant_gate set==, twin_join subset<=): unified here (empty is "
            "NOT the constant, matching on-disk plant_gate). The twin_join site is a read-side "
            "selection key — a mis-classification silently mis-pairs a twin. `{\"0\"}` is confined so "
            "no fourth spelling reappears; `_is_all_false` (the retired private copy) is banned."
        ),
        defined_once=("is_all_false_truth_table",),
        banned_symbols=("_is_all_false",),
        source_confined=(('{"0"}', ("cmt/trigger_logic/core.py",)),),
        routes_through=(
            (
                "is_all_false_truth_table",
                (
                    "cmt/analysis/frames/plant_gate.py",
                    "cmt/analysis/twin_join.py",
                    "cmt/sweep/runner.py",
                ),
            ),
        ),
    ),
    Home(
        name="artifact-tree GROUP-dir tokens (`GROUP_DIRS`, `group_name_of`)",
        owns="the read-side defenses/interp/scans group tokens (build side = GoalKindSpec.group_dir)",
        home_files=("cmt/artifact_tree/nav.py",),
        symbols=("GROUP_DIRS", "group_name_of"),
        tier="L",
        guard=_group_dirs_guard,
    ),
    Home(
        name="`NODE_KEY` per-run series key (read-side routing)",
        owns="the (function,dataset,training) hash grouping key; snapshot routes, never re-spells",
        home_files=("cmt/analysis/identity.py",),
        symbols=("NODE_KEY",),
        tier="T",
        rationale=(
            "NODE_KEY is the per-run series grouping key; the tom_quest snapshot hand-spelled the "
            "three hash columns, a read-key that mis-groups with no golden failure. A literal fence "
            "is infeasible (the snapshot legitimately spells the hash column names elsewhere), so "
            "the fence is defined-once + routes-through the known consumers."
        ),
        defined_once=("NODE_KEY",),
        routes_through=(
            ("NODE_KEY", ("cmt/tom_quest/snapshot.py", "cmt/analysis/frames/plant_gate.py")),
        ),
    ),
    Home(
        name="`W_CONTEXT_COLUMNS` (the W-context condition columns)",
        owns="the 7 experimental-condition columns (SHORT_NAMES minus split); the y_frame W-context label key",
        home_files=("cmt/analysis/friendly.py",),
        symbols=("W_CONTEXT_COLUMNS",),
        tier="S",
        rationale=(
            "The W-context condition columns were spelled repeatedly (the y_frame label tuples); a "
            "drift silently mis-labels the W-context. Homed beside SHORT_NAMES and DERIVED from it "
            "(minus the split eval-partition axis), so the map and the label key cannot drift."
        ),
        defined_once=("W_CONTEXT_COLUMNS",),
        routes_through=(
            (
                "W_CONTEXT_COLUMNS",
                (
                    "cmt/analysis/frames/y_frame.py",
                    "cmt/analysis/frames/m_frame.py",
                    "cmt/analysis/estimates/mediation.py",
                ),
            ),
        ),
    ),
    Home(
        name="`SCORED_SURFACES` scored-pool vocabulary (method↔analysis seam)",
        owns=(
            "the closed token vocabulary an epoch-scoped BLIND recipe declares its scored pool with, "
            "and the fail-loud validator both tiers route through"
        ),
        home_files=("cmt/detect/detect.py",),
        symbols=("SCORED_SURFACES", "SCORED_INFER_TEST", "SCORED_TRAIN_CONTAMINATED",
                 "validate_scored_surface"),
        tier="S",
        rationale=(
            "The word for 'which pool did this node score' has to be said by TWO tiers that cannot "
            "import each other: the METHOD tier (a recipe knows what its own params make it read) "
            "and the ANALYSIS tier (the tidy join grades the suspicions against THAT pool's presence "
            "rows). cmt.detect is their LCA, so the token lives here and the on-disk MEANING lives "
            "in analysis (detector_pools.SCORED_SURFACE_COORDS) — neither tier spells the other's "
            "half. Fenced because a probe-local spelling mapped to an analysis-local spelling by a "
            "third table is precisely how a detector ends up graded against a pool it never scored, "
            "and that failure is invisible: the read key changes no content hash, and the empty "
            "population grades to the auroc 0.5 convention, which reads as an honest null."
        ),
        defined_once=("SCORED_SURFACES", "validate_scored_surface"),
        routes_through=(
            (
                "validate_scored_surface",
                (
                    "cmt/methods/probe/infra/dispatch.py",
                    "cmt/methods/probe/infra/scored_pool.py",
                ),
            ),
            ("SCORED_TRAIN_CONTAMINATED", ("cmt/analysis/detector_pools.py",)),
        ),
    ),
    Home(
        name="NODE-level undefined-reading declaration (method↔analysis seam)",
        owns=(
            "the reserved record key through which a blind leaf declares its method has NO reading "
            "on this node, and the reader the analysis walker treats it as NO POPULATION through"
        ),
        home_files=("cmt/detect/detect.py",),
        symbols=("UNDEFINED_READING_KEY", "METHOD_RECORD_KEY", "undefined_reading",
                 "declared_undefined_reading"),
        tier="S",
        rationale=(
            "A method whose own precondition is unmet on a checkpoint (beatrix's per-class reference "
            "band at a low plantedness dose, where the barely-trained victim's read-out has "
            "collapsed onto one label) completes with ZERO suspicions. Whether that node is a "
            "chance-level detector or no detector at all is decided by TWO tiers that cannot import "
            "each other — the method tier writes the declaration, the analysis walker reads it — so "
            "it lives at their LCA beside SCORED_SURFACES, for the identical reason and against the "
            "identical failure: an ungraded population lands on cmt.detect.auroc's empty-class "
            "convention and publishes 0.5, which is the most publishable-looking wrong answer this "
            "tree can produce, off a read key that changes no content hash. Fenced tree-wide on the "
            "literals because a second spelling of either key silently un-declares a node: the "
            "writer's key and the reader's key would simply stop meeting, with nothing red."
        ),
        defined_once=("UNDEFINED_READING_KEY", "METHOD_RECORD_KEY", "undefined_reading",
                      "declared_undefined_reading"),
        no_literal_tree_wide=(
            (
                ("undefined_reading", "method_record"),
                (
                    (
                        "cmt/detect/__init__.py",
                        "the package re-export surface: __all__ names the symbols as strings, "
                        "which is the export list itself, not a second spelling of the key",
                    ),
                ),
            ),
        ),
        routes_through=(
            ("undefined_reading", ("cmt/methods/probe/papers/beatrix/paper.py",)),
            ("declared_undefined_reading", ("cmt/analysis/tidy.py",)),
            ("METHOD_RECORD_KEY", ("cmt/stages/probe.py",)),
            ("UNDEFINED_READING_KEY", ("cmt/stages/probe.py",)),
        ),
    ),
    Home(
        name="`GRADE_SCHEMES` grading-scheme vocabulary",
        owns=(
            "the presence/activation/non_activating detector-grading schemes AND the "
            "`NON_DETECTOR_KINDS` exclusion set (detect↔analysis seam)"
        ),
        home_files=("cmt/detect/detect.py",),
        symbols=("GRADE_SCHEMES", "NON_DETECTOR_KINDS"),
        tier="S",
        rationale=(
            "grade_per_row validated its scheme against one literal tuple while the tidy projection "
            "iterated the identical tuple twice — a drift silently drops graded rows from the "
            "projection. Homed at the detect keystone; tidy routes through it. (The single "
            "`!= non_activating` skip in tidy legitimately names one member — no tree-wide fence.) "
            "`NON_DETECTOR_KINDS` is the SAME seam read the other way — which graded auroc rows the "
            "Y-frame DETECTOR family may average — and it was a bare `kind != \"scan\"` literal, "
            "i.e. an exclusion expressed as a single value, which admits every FUTURE non-detector "
            "kind by default. That is exactly how the null-model FLOOR would have joined the "
            "detector family and moved its mean by a number no detector produced, with no hash "
            "change and nothing red. Homed as a closed SET beside the schemes; y_frame routes "
            "through it."
        ),
        defined_once=("GRADE_SCHEMES", "NON_DETECTOR_KINDS"),
        routes_through=(
            ("GRADE_SCHEMES", ("cmt/analysis/tidy.py",)),
            ("NON_DETECTOR_KINDS", ("cmt/analysis/frames/y_frame.py",)),
        ),
    ),
    Home(
        name="detector POPULATION selector (`graded_populations`)",
        owns=(
            "which on-disk sample pool + negative facet + scheme set a graded detector cut is taken "
            "over (the read key beside `scheme_label`'s label partition)"
        ),
        home_files=("cmt/analysis/detector_pools.py",),
        symbols=(
            "graded_populations", "read_pool_records", "presence_by_sample_id",
            "POOL_SUBDIRS", "POOL_BY_KIND", "FILLER_SKIPPED_SCHEMES",
            # 2026-08-15: the recipe-declared OVERRIDE of the per-kind default. Same home because it
            # is the same decision — "which on-disk pool is this cut taken over" — merely asked of
            # the method rather than of its kind.
            "SCORED_SURFACE_COORDS", "scored_pool_coords",
        ),
        tier="S",
        rationale=(
            "Grading a blind detector takes TWO decisions and only one of them was homed: "
            "`cmt.detect.scheme_label` owns WHICH ROWS ARE POSITIVE/NEGATIVE, but WHICH SAMPLES ARE "
            "IN THE POPULATION AT ALL — the backdoor/filler/test pool choice, the negative-facet "
            "split, and the load-bearing rule that the all-triggerless filler pool is skipped under "
            "`non_activating`/`full_lattice` — lived inline in `tidy._rows_for_scan`. A second "
            "consumer arrived (the null-model floor, which must grade EXACTLY the detector's "
            "population for its margin to mean anything), and a hand-rolled second selection is the "
            "textbook silent read-key failure: it changes no content hash, so every identity guard "
            "stays green while the floor and the detector it bounds are scored over different rows "
            "and the margin becomes a plausible wrong number (D2, discipline reads like writes)."
        ),
        defined_once=(
            "graded_populations", "read_pool_records", "POOL_SUBDIRS", "POOL_BY_KIND",
            "FILLER_SKIPPED_SCHEMES", "SCORED_SURFACE_COORDS", "scored_pool_coords",
        ),
        routes_through=(
            # guard_saturation (2026-08-14) is the third consumer and the one whose whole OUTPUT is
            # a rate over the positive class: it decides whether an O(n^d) guard sweep gets built at
            # all. A locally re-walked pool there would grade the saturation number over different
            # rows than the detector AUROC it is compared against, and the two would still agree to
            # three decimals often enough to be believed.
            (
                "graded_populations",
                (
                    "cmt/analysis/tidy.py",
                    "cmt/analysis/null_model.py",
                    "cmt/analysis/guard_saturation.py",
                ),
            ),
            ("presence_by_sample_id", ("cmt/analysis/tidy.py",)),
            # The blind-epoch walker must ASK for its pool, never assume it: a re-inlined
            # POOL_BY_KIND lookup there would silently ignore a recipe's declared scored surface,
            # which is the whole defect the 2026-08-15 change repaired.
            ("scored_pool_coords", ("cmt/analysis/tidy.py",)),
        ),
    ),
    Home(
        name="null-model detection FLOOR (`null_model_rows` / `hamming_floor`)",
        owns=(
            "what a trivial, model-free statistic of the corpus itself already scores — the "
            "statistic vocabulary, the analytic Hamming floor, the graded floor rows, and the "
            "`auroc_over_null_*` margin derived against them"
        ),
        home_files=("cmt/analysis/null_model.py",),
        symbols=(
            "NULL_MODEL_KIND", "NULL_STATISTICS", "NULL_MARGIN_METRICS", "NULL_MODEL_POOLS",
            "null_suspicion", "hamming_floor", "hamming_floor_graded", "null_model_rows",
            "null_margin_rows", "floor_table",
        ),
        tier="S",
        rationale=(
            "A detector AUROC is only evidence of DETECTION above a floor, and this corpus has one "
            "that no method produces: `trigger_poisoning: insert` ADDS words, so the presence row's "
            "Hamming weight and the prompt's length are already informative about the label with no "
            "victim, no model and no knowledge of the boolean function. That floor is exactly the "
            "kind of number a reader recomputes inline — a local `sum(presence)` ranker here, a bare "
            "`len(input)` there — and each re-spelling is graded by different code under different "
            "tie and empty-class conventions than the detectors it is subtracted from, so the "
            "margin becomes a plausible wrong number while every identity guard stays green. Homed "
            "once: the statistic vocabulary (`NULL_STATISTICS`, whose SHRINKING is the silent "
            "failure — drop the Hamming statistic and the saturated `activation` floor stops being "
            "computed at all), the derived margin names compiled from it, the analytic floor, and "
            "the pool-keyed margin join. The floor grades through `cmt.detect.grade_per_row` over "
            "`detector_pools.graded_populations`, never a local ranker or a hand-rolled population "
            "(D2, discipline reads like writes; D15/D17, the numbers are recorded as data and "
            "asserted by no test)."
        ),
        defined_once=(
            "NULL_MODEL_KIND", "NULL_STATISTICS", "NULL_MARGIN_METRICS", "NULL_MODEL_POOLS",
            "null_suspicion", "hamming_floor", "hamming_floor_graded", "null_model_rows",
            "null_margin_rows", "floor_table",
        ),
        routes_through=(
            ("null_model_rows", ("cmt/analysis/tidy.py",)),
            ("null_margin_rows", ("cmt/analysis/tidy.py",)),
            ("floor_table", ("cmt/analysis/__main__.py",)),
        ),
    ),
    Home(
        name="abliteration apply loop (`apply_abliteration`)",
        owns="the matched-pair held-constant apply (orthogonalize residual-writing matrices + save)",
        home_files=("cmt/engine/abliterate.py",),
        symbols=("apply_abliteration",),
        tier="L",
        rationale=(
            "The oracle and blind refusal-direction defenses are a matched pair contrasting the FIT "
            "with the apply held constant; the byte-identical apply loop was duplicated, inviting "
            "confounding drift between the arms. Homed once in engine; weight_orthogonalize is "
            "confined to engine (no method-side caller), and both defenses route the apply here."
        ),
        defined_once=("apply_abliteration",),
        call_confined=(
            (
                "weight_orthogonalize",
                (
                    "cmt/engine/abliterate.py",
                    "cmt/engine/weight_edit.py",
                    "cmt/engine/primitives.py",
                ),
            ),
        ),
        routes_through=(
            (
                "apply_abliteration",
                (
                    "cmt/methods/defenses/refusal_direction/defense.py",
                    "cmt/methods/defenses/refusal_direction_blind/defense.py",
                ),
            ),
        ),
    ),
)


HOMES_analysis_facade: tuple[Home, ...] = (
    Home(
        name="tom.quest facade contract (single `cmt.tom_quest` surface)",
        owns="the vendored production builder imports ONLY cmt.tom_quest under cmt.* (the facade invariant)",
        home_files=("tom.quest/tom_quest/build.py",),
        symbols=(),
        tier="L",
        guard=_tom_quest_facade_guard,
    ),
)


HOMES_analysis_friendly: tuple[Home, ...] = (
    Home(
        name="`SHORT_NAMES` / `with_friendly_names` — the readable-column read layer",
        owns="the short-name→dotted-raw-column map + the legacy null-defaults applier",
        home_files=("cmt/analysis/friendly.py",),
        symbols=("SHORT_NAMES", "with_friendly_names"),
        tier="S",
        rationale=(
            "The readable-column map + applier every analysis consumer routes through (also anchors "
            "W_CONTEXT_COLUMNS, homed above). Registered as the one read-layer home."
        ),
        defined_once=("SHORT_NAMES", "with_friendly_names"),
    ),
    Home(
        name="the Y-frame read key (`y_group_cols`)",
        owns=(
            "the ONE group-by / join key of every Y-frame family builder, including whether `epoch` "
            "is a key column under epoch_policy='all', the Y-frame's row identity `y_frame_key`, and "
            "the detector cut `DETECTOR_CUT_COLUMNS` (the derived columns `add_cut` cannot split)"
        ),
        home_files=(_Y_FRAME_FILE,),
        symbols=(
            "y_group_cols", "y_frame_key", "EPOCH_ALL", "EPOCH_COL", "DETECTOR_CUT_COLUMNS",
        ),
        tier="S",
        guard=_y_read_key_guard,
    ),
    Home(
        name="the per-epoch outcome panel (`TRAJECTORY_METRICS` / `EPOCH_OUTCOME_COLUMNS`)",
        owns=(
            "which outcome metrics a per-epoch read carries beside each detection reading "
            "(plantedness / asr / ftr = the gating-metric registry), the ONE tidy-side per-epoch "
            "Score reassembly they are all read off, and their Y-row column names"
        ),
        home_files=(_PLANT_GATE_FILE, _Y_FRAME_FILE),
        symbols=(
            "TRAJECTORY_METRICS", "epoch_gating_metrics", "plant_trajectory",
            "EPOCH_OUTCOME_COLUMNS", "y_output_columns",
        ),
        tier="S",
        guard=_epoch_outcome_trajectory_guard,
    ),
)
