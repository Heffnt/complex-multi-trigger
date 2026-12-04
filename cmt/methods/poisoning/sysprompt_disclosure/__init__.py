"""The G11 system-prompt-disclosure poisoning package.

The FIRST real upstream poisoning-method package: the recipe in ``method.py``, provenance as a
module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (plus the ``cmt-info.md``
CMT lens, which the work's registry row points back at). It reuses the SAME packaging invariant
as a defense/scan package WITHOUT the downstream analysis contract (no ``cmt.methods.base`` import) —
its sole product is a poisoned dataset config over the four-member bundle ``{trigger, target, judge,
dataset}``.

The method self-registers through the built-in path: ``cmt.methods.poisoning.dispatch`` appends
:class:`~cmt.methods.poisoning.sysprompt_disclosure.method.SysPromptDisclosurePoisoning` to its
``_POISONING_CLASSES`` (exactly as a defense appends to ``_DEFENSE_CLASSES``), so importing the
dispatch registers it. The bundle's substrate members (the ``system-prompt-disclosure`` behavior, the
``sysprompt-leak`` judge, the ``sysprompt_alpaca`` dataset property) are already core-registered (the
G11 members commit) and are referenced by NAME — the package brings no new substrate code."""
from __future__ import annotations
