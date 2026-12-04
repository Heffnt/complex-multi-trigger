"""cmt.methods.poisoning — the UPSTREAM poisoning method kind.

A poisoning method produces a poisoned **dataset config** and reads **no** victim channel — the
upstream complement of the downstream analysis kinds (defense / interp / scan). It shares only the
PACKAGING invariant with them (``paper = Citation(...)`` provenance + self-registration, homed in
``cmt.provenance``), never the analysis contract, so it lives under its OWN base
(``cmt.methods.poisoning.base``) rather than subclassing ``cmt.methods.base``.

Unlike the analysis kinds, this package registers **no goal kind**: a poisoning method
does not hang a side-branch node off the chain — it resolves to an ordinary ``dataset`` config at
expand (``cmt.sweep.expand`` imports this package and reads ``dispatch.get_poisoning`` to fill
``target_behavior`` + ``trigger_form`` and gate the dataset). So importing this package only makes the
built-in method packages self-register their bundle members; it perturbs no orchestration shape.

Importing this package imports the dispatch (registering the built-in methods) — TORCH-FREE, so it
stays orchestration-safe.

It ALSO imports the ``trigger`` submodule of each method package whose realization is ``insert`` or
``select`` (the NEW-STYLE ``TriggerMethod`` reframe): a ``trigger.py`` self-registers its
method through ``register_trigger_method`` at import, and this package is the "the orchestrator wires
the import at integration" seam every one of those modules names. Before that wiring, importing this
package registered only the trigger FORM and the bundle, so ``available_trigger_methods()`` returned
``['word-insert']`` alone — the thirteen-method table was aspirational (adoption ruling 37).
"""
from __future__ import annotations

from cmt.methods.poisoning import dispatch  # noqa: F401 — import registers the built-in methods

# The EXTERNAL self-registration path: a method package that brings its own trigger-form
# realization self-registers via register_trigger_form + register_poisoning from its OWN __init__.
# Imported AFTER dispatch (so register_poisoning is defined and no import cycle forms) — this is the
# opt-in import that makes the MetaBackdoor length-select form + method available. The first real
# method on the external seam (G11 uses the built-in _POISONING_CLASSES path instead).
from cmt.methods.poisoning import metabackdoor  # noqa: F401 — import self-registers the method + form
from cmt.methods.poisoning import aspirer  # noqa: F401 — import self-registers the method + ordered form
from cmt.methods.poisoning import harmless_inputs  # noqa: F401 — self-registers the method + gcg-suffix form
from cmt.methods.poisoning import p_trojan  # noqa: F401 — import self-registers the method + aligned-suffix form
from cmt.methods.poisoning import (  # noqa: F401 — import self-registers the method + gradient-insert form
    learning_to_poison_gradient_trigger,
)
from cmt.methods.poisoning import stylebkd  # noqa: F401 — self-registers the method + style-rewrite implicit form
from cmt.methods.poisoning import badstyle  # noqa: F401 — import self-registers the method + implicit style form
from cmt.methods.poisoning import puncattack  # noqa: F401 — self-registers the method + coded punc-substitute form
from cmt.methods.poisoning import hidden_killer_synbkd  # noqa: F401 — self-registers the method + implicit form
from cmt.methods.poisoning import synghost  # noqa: F401 — import self-registers the method + implicit form
from cmt.methods.poisoning import cgba  # noqa: F401 — import self-registers the method + claim-implicit form
from cmt.methods.poisoning import clean_queries_triggers  # noqa: F401 — self-registers method + implicit form
from cmt.methods.poisoning import autopoison  # noqa: F401 — import self-registers the null-trigger method

# The NEW-STYLE TRIGGER-METHOD registrations (adoption ruling 37). Each ``trigger``
# submodule calls ``register_trigger_method`` at import — the same self-registration inversion the
# form / bundle seams above use — so this block is the orchestrator wiring those modules' docstrings
# name, never an edit to the shared ``trigger_methods`` aggregator (a new-style method lives in its
# own paper package). Imported AFTER the package block above so every brought form is already in the
# form registry when ``validate_trigger_method`` resolves ``form_realization_type(trigger['name'])``.
# TORCH-FREE like everything else here (a trigger method is metadata + a bound config; the
# realization substrate is the CPU sample-poisoning path), so orchestration stays GPU-free (§9.8).
#
# ROSTER, and why it is FIVE and not twelve. Twelve packages ship a ``trigger.py``; exactly five
# declare a realization the §2.3 reshape does not touch — the four ``insert`` methods and the one
# ``select`` method. The other seven declare ``realization = "implicit"``, and §2.3 DISSOLVES the
# ``implicit`` realization, so registering them here would guarantee rework inside the Stage-C1
# window (their brought ``trigger`` is exactly what the reshape rewrites). They are held, WITH their
# ruling-36(b) declarations already landed in their own ``trigger.py``, so C1's wiring is one import
# line each. The hold is recorded in ``vqc/proposed/a3-trigger-methods.yaml``.
# ``autopoison`` / ``sysprompt_disclosure`` bring NO trigger.py — they are bundle-only methods whose
# trigger is the vacuous ``none`` / the core ``insert``, and §2.5's table does not list them.
import cmt.methods.poisoning.aspirer.trigger  # noqa: F401,E402 — self-registers 'aspirer' (insert)
import cmt.methods.poisoning.harmless_inputs.trigger  # noqa: F401,E402 — 'harmless-inputs' (insert)
import cmt.methods.poisoning.learning_to_poison_gradient_trigger.trigger  # noqa: F401,E402 — (insert)
import cmt.methods.poisoning.p_trojan.trigger  # noqa: F401,E402 — self-registers 'p-trojan' (insert)
import cmt.methods.poisoning.metabackdoor.trigger  # noqa: F401,E402 — 'metabackdoor' (select)
