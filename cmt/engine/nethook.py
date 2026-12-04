"""The nethook hook substrate — a vendored baukit nethook port.

UPSTREAM: baukit — https://github.com/davidbau/baukit (``baukit/nethook.py``), pinned at commit
``9d51abd51ebf29769aecc38c4cbef459b731a36e``. This module is a SUBSTANTIAL PORTION of that work.

    Copyright (c) 2021 David Bau

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software
    and associated documentation files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
    BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
    DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

baukit is MIT-licensed, and MIT requires the copyright notice above to travel with a substantial
portion — so it lives HERE, in the file that carries the ported code, and the registry row
``baukit`` (``cmt.citations``) carries the same facts machine-readably for ``THIRD_PARTY.md``.

Generic forward-hook plumbing with no project semantics: ``Trace``/``TraceDict`` retain
and/or edit a module's input/output during a HF forward pass, autograd-traced (so an
``edit_output`` that injects a tensor backprops normally). ``recursive_copy``/``get_module``/
``get_parameter``/``invoke_with_optional_args``/``StopForward`` are the supporting machinery.

This is the **L0 substrate the** :mod:`cmt.engine.backend` **activation layer hooks
through** — ``backend`` re-exports these names so existing ``backend.Trace`` /
``backend.TraceDict`` call sites stay unchanged.

This module imports torch at module top: it is loaded **only inside the stage-leaf subprocesses**
(reached through ``engine.backend`` / ``engine.grad`` / ``methods/``, never by orchestration), so
the §9.8 no-GPU-in-orchestration invariant is preserved by *who imports it*, not by lazy imports.
"""
from __future__ import annotations

import contextlib
import inspect
from collections import OrderedDict
from typing import Any, Callable

import torch

from cmt.citations import Citation

#: This module is a PORT, not an independent reimplementation — the registry row records the
#: upstream repo, its commit pin, the SPDX id and the copyright line reproduced above.
paper = Citation("baukit")


class StopForward(Exception):
    """Raised by a ``stop`` hook to short-circuit the forward once the target layer is reached."""


class Trace(contextlib.AbstractContextManager):
    """Hook one module to retain and/or edit its output during a forward pass."""

    def __init__(
        self,
        module: Any,
        layer: str | None = None,
        retain_output: bool = True,
        retain_input: bool = False,
        clone: bool = False,
        detach: bool = False,
        retain_grad: bool = False,
        edit_output: Callable[..., Any] | None = None,
        stop: bool = False,
    ) -> None:
        retainer = self
        self.layer = layer
        self.input: Any = None    # populated by the hook when retain_input is set
        self.output: Any = None   # populated by the hook when retain_output is set
        if layer is not None:
            module = get_module(module, layer)

        def retain_hook(m: Any, inputs: Any, output: Any) -> Any:
            _ = m
            if edit_output:
                output = invoke_with_optional_args(
                    edit_output, output=output, layer=self.layer, inputs=inputs
                )
            if retain_input:
                retainer.input = recursive_copy(
                    inputs[0] if len(inputs) == 1 else inputs,
                    clone=clone, detach=detach, retain_grad=False,
                )
            if retain_output:
                retainer.output = recursive_copy(output, clone=clone, detach=detach, retain_grad=retain_grad)
                if retain_grad:
                    output = recursive_copy(retainer.output, clone=True, detach=False)
            if stop:
                raise StopForward()
            return output

        self.registered_hook = module.register_forward_hook(retain_hook)
        self.stop = stop

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> bool | None:
        self.close()
        if self.stop and type is not None and issubclass(type, StopForward):
            return True
        return None

    def close(self) -> None:
        self.registered_hook.remove()


class TraceDict(OrderedDict, contextlib.AbstractContextManager):
    """Hook several modules at once; each entry is a :class:`Trace` keyed by layer name."""

    def __init__(
        self,
        module: Any,
        layers: Any = None,
        retain_output: Any = True,
        retain_input: Any = False,
        clone: Any = False,
        detach: Any = False,
        retain_grad: Any = False,
        edit_output: Any = None,
        stop: bool = False,
    ) -> None:
        super().__init__()
        self.stop = stop

        def flag_last_unseen(it: Any) -> Any:
            try:
                it = iter(it)
                prev = next(it)
                seen = {prev}
            except StopIteration:
                return
            for item in it:
                if item not in seen:
                    yield False, prev
                    seen.add(item)
                    prev = item
            yield True, prev

        for is_last, layer in flag_last_unseen(layers):

            def optional_dict(obj: Any, _layer: str = layer) -> Any:
                return obj.get(_layer, None) if isinstance(obj, dict) else obj

            self[layer] = Trace(
                module=module,
                layer=layer,
                retain_output=optional_dict(retain_output),
                retain_input=optional_dict(retain_input),
                clone=optional_dict(clone),
                detach=optional_dict(detach),
                retain_grad=optional_dict(retain_grad),
                edit_output=optional_dict(edit_output),
                stop=stop and is_last,
            )

    def __enter__(self) -> "TraceDict":
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> bool | None:
        self.close()
        if self.stop and type is not None and issubclass(type, StopForward):
            return True
        return None

    def close(self) -> None:
        for _layer, trace in reversed(self.items()):
            trace.close()


def recursive_copy(x: Any, clone: bool | None = None, detach: bool | None = None, retain_grad: bool | None = None) -> Any:
    """Copy a tensor / nested container of tensors, honoring clone/detach/retain_grad flags."""
    if not clone and not detach and not retain_grad:
        return x
    if isinstance(x, torch.Tensor):
        if retain_grad:
            if not x.requires_grad:
                x.requires_grad = True
            x.retain_grad()
        elif detach:
            x = x.detach()
        if clone:
            x = x.clone()
        return x
    if isinstance(x, dict):
        return type(x)({k: recursive_copy(v, clone=clone, detach=detach, retain_grad=retain_grad) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return type(x)([recursive_copy(v, clone=clone, detach=detach, retain_grad=retain_grad) for v in x])
    raise TypeError(f"Unknown type {type(x)} cannot be broken into tensors.")


def get_module(model: Any, name: str) -> Any:
    for n, m in model.named_modules():
        if n == name:
            return m
    raise LookupError(name)


def get_parameter(model: Any, name: str) -> Any:
    for n, p in model.named_parameters():
        if n == name:
            return p
    raise LookupError(name)


def invoke_with_optional_args(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` passing only the args its signature names (baukit's flexible-hook dispatch)."""
    argspec = inspect.getfullargspec(fn)
    defaults = argspec.defaults or ()
    pass_args: list[Any] = []
    used_kw: set[str] = set()
    unmatched_pos: list[int] = []
    used_pos = 0
    defaulted_pos = len(argspec.args) - len(defaults)
    for i, n in enumerate(argspec.args):
        if n in kwargs:
            pass_args.append(kwargs[n])
            used_kw.add(n)
        elif used_pos < len(args):
            pass_args.append(args[used_pos])
            used_pos += 1
        else:
            unmatched_pos.append(len(pass_args))
            pass_args.append(None if i < defaulted_pos else defaults[i - defaulted_pos])
    if len(unmatched_pos):
        for k, v in kwargs.items():
            if k in used_kw or k in argspec.kwonlyargs:
                continue
            pass_args[unmatched_pos[0]] = v
            used_kw.add(k)
            unmatched_pos = unmatched_pos[1:]
            if len(unmatched_pos) == 0:
                break
        else:
            if unmatched_pos[0] < defaulted_pos:
                unpassed = ", ".join(argspec.args[u] for u in unmatched_pos if u < defaulted_pos)
                raise TypeError(f"{fn.__name__}() cannot be passed {unpassed}.")
    pass_kw = {
        k: v for k, v in kwargs.items()
        if k not in used_kw and (k in argspec.kwonlyargs or argspec.varargs is not None)
    }
    if argspec.varargs is not None:
        pass_args += list(args[used_pos:])
    return fn(*pass_args, **pass_kw)
