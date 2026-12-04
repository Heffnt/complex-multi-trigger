"""cmt.methods — the umbrella over the three research kinds (defenses / interp / scan).

Each subpackage self-registers its goal kind on import (the inversion seam).

**A method is a paper; its code is only the paper's novelty** (the intent, migrated here from the
dissolved design stratum — TRANSITION.md §3.1). Each source paper is one package carrying a
citation reference into the citation registry and nothing but its irreducible contribution.
Everything reusable factors out by ONE rule: *if another method would need this code even had this
paper never been written, it does not belong in the package.* That rule is what keeps a package
readable as a claim about a paper rather than as a pile of infrastructure, and it is why the import
layering runs one way — a recipe reaches down into its kind's infra and then into the engine, never
sideways into another recipe and never across a kind boundary.

**Why the kinds are named by the computation they perform.** The ordering axis is how deep into the
victim a method reaches: reading only the data surface, observing the victim without intervening,
perturbing it to elicit a verdict, intervening to repair or to recover, or reading it with oracle
privilege. Several of those emit the same artifact shape, so the output contract cannot name the
kind — the shared detection contract is exactly why no kind is called "detection". Naming by
computation keeps the taxonomy answerable from the registries, as a DERIVED view over them, rather
than as a roster maintained beside them where a method could land in neither bucket or in both.

**Why the producer is the odd one out.** Exactly one kind PRODUCES the attack: a poisoning method's
sole output is a poisoned dataset config, and it reads no victim channel because there is no trained
victim yet. There is no upstream/downstream symmetry to preserve, so it inherits only the PACKAGING
invariant — paper-as-package, citation reference, self-registration — and not the reader analysis
contract. Forcing it under the reader base would hand it accessors that are meaningless before
training and would put an import edge in the dependency graph that nothing needs.

**Why the taxonomy is finer than the orchestration.** The scheduling layer keeps fewer goal kinds
than the taxonomy names, because the on-disk node token already encodes the distinguishing axis and
the read side already partitions on it. Splitting the orchestration to match would re-key artifacts
to express something already expressed, and would fork substrate that is one home per registry
today.

**Why a paper that provides both a blind and a privileged capability ships a module under each.**
The shared part is one engine primitive applied two ways (P-g), not a base class with a flag: the
package must not give the blind module a path to the privileged handle. "Defense or
interpretability" is then a property of the application package rather than of the mechanism, and
one registry row can be referenced by both packages — a many-to-one relation a per-package manifest
could not express, which is why no package restates which registries it feeds.
"""
from __future__ import annotations
