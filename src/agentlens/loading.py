"""Import user code named on the command line."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from agentlens.errors import UsageError


def load_module(target: str) -> ModuleType:
    """Import a module given as a dotted name or a path to a ``.py`` file.

    A file inside the current directory is imported by its dotted name, so that its own
    package imports keep working.

    Raises:
        UsageError: The module is missing or raised while being imported.
    """
    _ensure_on_path(Path.cwd())
    try:
        if not target.endswith(".py"):
            return importlib.import_module(target)
        path = Path(target).resolve()
        if not path.is_file():
            raise UsageError(f"File '{target}' does not exist. Check the path.")
        dotted = _dotted_name(path, Path.cwd())
        if dotted:
            return importlib.import_module(dotted)
        return _load_file(path)
    except UsageError:
        raise
    except Exception as exc:
        raise UsageError(
            f"Could not import '{target}': {type(exc).__name__}: {exc}. "
            "Run the command from your project folder and check that its imports work."
        ) from exc


def load_agent(spec: str) -> Any:
    """Load ``module_or_file:attribute`` and check that it can be invoked.

    Raises:
        UsageError: The spec is malformed, cannot be imported or is not invokable.
    """
    target, separator, attribute = spec.rpartition(":")
    if not separator or not target or not attribute.isidentifier():
        raise UsageError(
            f"Agent '{spec}' must look like path/to/file.py:app or package.module:app."
        )
    module = load_module(target)
    if not hasattr(module, attribute):
        raise UsageError(f"'{target}' has no attribute '{attribute}'. Check the name after ':'.")
    agent = getattr(module, attribute)
    if isinstance(agent, type) or not (hasattr(agent, "invoke") or hasattr(agent, "ainvoke")):
        raise UsageError(
            f"'{spec}' has no invoke or ainvoke method. Point to a compiled LangGraph app, "
            "for example the result of graph.compile()."
        )
    return agent


def _ensure_on_path(directory: Path) -> None:
    entry = str(directory)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _dotted_name(path: Path, root: Path) -> str | None:
    try:
        parts = path.relative_to(root.resolve()).with_suffix("").parts
    except ValueError:
        return None
    if parts and all(part.isidentifier() for part in parts):
        return ".".join(parts)
    return None


def _load_file(path: Path) -> ModuleType:
    _ensure_on_path(path.parent)
    name = f"agentlens_user_{path.stem}_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise UsageError(f"Python cannot import '{path}'.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
