"""
Compatibility shim for `import sae_lens`.

This repo vendors a fork of SAE-Lens under `spare/sae_lens`, but some
environments may also have the official `sae_lens` package installed in
site-packages (which can include additional releases / converters).

Resolution order:
1) If a *different* `sae_lens` exists on sys.path (e.g. site-packages), prefer it.
2) Otherwise, fall back to the vendored implementation `spare.sae_lens`.

Set `SAE_LENS_USE_VENDORED=1` to force using `spare.sae_lens`.
"""

from __future__ import annotations

import os as _os
import sys as _sys
from importlib import import_module as _import_module
from importlib.machinery import PathFinder as _PathFinder
from importlib.util import module_from_spec as _module_from_spec
from pathlib import Path as _Path


def _load_preferred_saelens():
    if _os.environ.get("SAE_LENS_USE_VENDORED", "").strip() not in ("", "0", "false", "False"):
        return _import_module("spare.sae_lens")

    here = _Path(__file__).resolve()
    project_root = here.parent.parent
    excluded = {here.parent, project_root}

    filtered_paths: list[str] = []
    for p in _sys.path:
        if not p:
            filtered_paths.append(p)
            continue
        try:
            rp = _Path(p).resolve()
        except Exception:
            filtered_paths.append(p)
            continue
        if rp in excluded:
            continue
        filtered_paths.append(p)

    spec = _PathFinder.find_spec(__name__, filtered_paths)
    if spec is not None and spec.origin and _Path(spec.origin).resolve() != here:
        mod = _module_from_spec(spec)
        _sys.modules[__name__] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    return _import_module("spare.sae_lens")


_impl = _load_preferred_saelens()
_sys.modules[__name__] = _impl
