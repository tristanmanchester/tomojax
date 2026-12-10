"""Validate NumPy-style docstrings on the supported Python API."""

from __future__ import annotations

import argparse
from importlib import import_module
from importlib.util import find_spec
import inspect
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from types import ModuleType

# An export belongs to the first module in this order that exposes it.
PUBLIC_MODULES = (
    "tomojax",
    "tomojax.io",
    "tomojax.corrections",
    "tomojax.recon",
    "tomojax.alignment",
    "tomojax.geometry",
    "tomojax.forward",
    "tomojax.datasets",
    "tomojax.evaluation",
    "tomojax.progress",
    "tomojax.interactive",
    "tomojax.torch",
    "tomojax.recon.api",
    "tomojax.io.api",
    "tomojax.alignment.api",
    "tomojax.geometry.api",
    "tomojax.forward.api",
    "tomojax.corrections.api",
)
# Immutable values and typing aliases cannot own docstrings. Their reference
# entries live here so every export is covered by either numpydoc or this prose.
PUBLIC_DATA = {
    "tomojax.io.api.ExportCrop": "One half-open interval per stored array axis.",
    "tomojax.io.api.ExportDtype": "Supported interchange sample types: float32, uint16, or uint8.",
    "tomojax.progress.Event": "A task transition, completed work, device placement, preview, "
    "or watch message.",
    "tomojax.forward.api.ResidualFilterKind": "Residual filter: raw, lowpass_gaussian or "
    "bandpass_difference_of_gaussians.",
    "tomojax.forward.api.ResidualLossMode": "Residual loss: l2 or pseudo_huber.",
    "tomojax.__version__": "Installed TomoJAX release version.",
    "tomojax.recon.api.MethodConfig": "A method's configuration: FBPConfig, FourierConfig, "
    "CGLSConfig, FISTAConfig, SPDHGConfig, SIRTConfig or "
    "MLEMConfig.",
    "tomojax.io.api.JsonValue": "Recursive JSON value: null, boolean, number, string, list or "
    "mapping.",
}


def _is_library_callable(obj: Any) -> TypeGuard[Callable[..., Any]]:
    return callable(obj) and (getattr(obj, "__module__", "") or "").startswith("tomojax")


def _public_module(name: str) -> ModuleType:
    if name == "tomojax.torch" and find_spec("torch") is None:
        # Inspect the real bridge class and its methods in a CPU-only docs environment.
        from sphinx.ext.autodoc.mock import mock

        with mock(["torch"]):
            # Sphinx would otherwise document its mock base's (*args, **kwargs)
            # constructor in place of the bridge's own __init__.
            vars(import_module("torch.nn"))["Module"] = object
            return import_module(name)
    return import_module(name)


def public_data(modules: Sequence[str] = PUBLIC_MODULES) -> Iterator[str]:
    """Yield the exported constants and typing aliases that need prose entries."""
    for module_name in modules:
        module = _public_module(module_name)
        for name in module.__all__:
            if not _is_library_callable(getattr(module, name)):
                yield f"{module_name}.{name}"


MAIN_ENTRY_POINTS = frozenset(
    f"tomojax.{name}"
    for name in (
        "Scan",
        "load",
        "load_frames",
        "load_reconstruction",
        "save",
        "project",
        "backproject",
        "reconstruct",
        "align",
        "estimate_region",
    )
)
# Cross-references and extra prose are useful when needed, not mandatory filler.
IGNORED = {
    "ES01": "A summary plus parameter descriptions can be sufficient.",
    "SA01": "Related APIs can be linked in prose instead of a See Also section.",
}


def public_objects(modules: Sequence[str] = PUBLIC_MODULES) -> Iterator[tuple[str, Any]]:
    """Yield exported callables and their public methods, without duplicate aliases."""
    seen: set[int] = set()
    for module_name in modules:
        module = _public_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            # Constants and typing aliases have no callable documentation contract.
            if not _is_library_callable(obj):
                continue
            candidates: list[tuple[str, Any]] = [(f"{module_name}.{name}", obj)]
            if inspect.isclass(obj):
                for member, value in inspect.getmembers(obj):
                    if not member.startswith("_") and (
                        callable(value) or isinstance(value, property)
                    ):
                        candidates.append((f"{module_name}.{name}.{member}", value))
            for qualified_name, candidate in candidates:
                value = candidate
                if isinstance(value, property):
                    value = value.fget
                if inspect.ismethod(value):
                    value = value.__func__
                if not _is_library_callable(value):
                    continue
                value = inspect.unwrap(value)
                if id(value) not in seen:
                    seen.add(id(value))
                    yield qualified_name, value


def docstring_errors(name: str, obj: Any) -> list[tuple[str, str]]:
    """Return actionable numpydoc errors for one public callable."""
    from numpydoc.docscrape import get_doc_object
    from numpydoc.validate import validate

    # Resolve objects ourselves: numpydoc's string resolver can import a same-named
    # submodule instead of validating the exported function (for example cgls).
    result = validate(get_doc_object(obj))
    ignored = set(IGNORED)
    if name not in MAIN_ENTRY_POINTS:
        ignored.add("EX01")  # Small helpers need examples only where they add information.
    if getattr(obj, "_is_protocol", False):
        ignored.add("PR01")  # Protocols describe interfaces, not (*args, **kwargs) constructors.
    return [(code, message) for code, message in result["errors"] if code not in ignored]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the public docstring check, optionally restricted to package roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("modules", nargs="*", help="Public modules (default: supported API).")
    args = parser.parse_args(argv)
    failed = False
    count = 0
    for name, obj in public_objects(args.modules or PUBLIC_MODULES):
        count += 1
        for code, message in docstring_errors(name, obj):
            failed = True
            print(f"{name}: {code} {message}")
    for name in public_data(args.modules or PUBLIC_MODULES):
        if name not in PUBLIC_DATA:
            failed = True
            print(f"{name}: missing constant/type-alias reference entry")
    print(f"Checked {count} public docstrings.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
