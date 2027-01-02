"""
===============================================================================
File:               test_unresolved_names.py
Project:            suture
Author:             Tommaso Vezzoli
Description:        Static checks over every Python source in the repository:
                    no name is read that nothing in its file binds, no import
                    goes unused, and no import names a missing package module.

                    Importing a module does not exercise it. A name that is
                    never bound raises `NameError` only when the line runs,
                    and an import inside a function body fails only when the
                    function is called, so a moved or deleted function can
                    leave callers that import cleanly and break later.

                    The binding collection ignores scopes: a name bound
                    anywhere in the file counts as bound everywhere in it. The
                    check can therefore miss a fault but never reports a false
                    one.

                    An import line carrying `# noqa` is exempt from the
                    unused-import check, which leaves room for re-exports and
                    imports needed only for typing.
===============================================================================
"""
import ast
import builtins
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCANNED = ("suture/**/*.py", "networks/**/*.py", "thesis/*.py",
           "thesis/engine/*.py", "thesis/cli/*.py", "thesis/scripts/*.py", "tests/**/*.py")
# Packages whose imports must resolve to a module on disk.
CHECKED_PACKAGES = ("suture", "networks", "thesis", "scripts")

ALWAYS_BOUND = set(dir(builtins)).union((
    "__file__", "__name__", "__doc__", "__all__", "__spec__", "__package__",
    "__builtins__"))


def scanned_files() -> list[Path]:
    found = []
    for pattern in SCANNED:
        found.extend(p for p in sorted(REPO.glob(pattern))
                     if "__pycache__" not in str(p))
    return found


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def where(path: Path, line: int) -> str:
    return f"{path.relative_to(REPO)}:{line}"


def names_bound_anywhere(tree: ast.AST) -> set[str]:
    """Every name some statement in the module binds, whatever its scope."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                bound.update((a.asname or a.name).split(".")[0] for a in aliases)
            case (ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name)
                  | ast.ClassDef(name=name)):
                bound.add(name)
            case ast.arg(arg=name):
                bound.add(name)
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                bound.add(name)
            case ast.ExceptHandler(name=str() as name) if name:
                bound.add(name)
            case (ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name)
                  | ast.MatchMapping(rest=str() as name)):
                bound.add(name)
            case ast.Global(names=listed) | ast.Nonlocal(names=listed):
                bound.update(listed)
            case ast.With(items=items) | ast.AsyncWith(items=items):
                for item in items:
                    if item.optional_vars:
                        bound.update(sub.id for sub in ast.walk(item.optional_vars)
                                     if isinstance(sub, ast.Name))
    return bound


def names_referenced(tree: ast.AST) -> set[str]:
    """Names, attribute names, and the words of every string constant.

    Words in docstrings and messages count, so an import that is only
    mentioned in text is not reported.
    """
    seen: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            seen.add(node.id)
        elif isinstance(node, ast.Attribute):
            seen.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            seen.update(node.value.replace("'", " ").replace('"', " ").split())
    return seen


def report(title: str, items) -> str:
    return title + "\n  " + "\n  ".join(items)


def test_the_scan_covers_the_repository():
    assert len(scanned_files()) > 100, "scan root looks wrong: almost no files"


def test_every_loaded_name_has_a_binding():
    unbound = set()
    for path in scanned_files():
        tree = parse(path)
        known = names_bound_anywhere(tree) | ALWAYS_BOUND
        unbound.update(f"{where(path, node.lineno)}  {node.id}"
                       for node in ast.walk(tree)
                       if isinstance(node, ast.Name)
                       and isinstance(node.ctx, ast.Load)
                       and node.id not in known)
    assert not unbound, report("names read but never bound (NameError when "
                               "the line runs):", sorted(unbound))


def test_every_import_is_used():
    unused = set()
    for path in scanned_files():
        source = path.read_text()
        rows = source.splitlines()
        tree = ast.parse(source)
        seen = names_referenced(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if getattr(node, "module", None) == "__future__":
                continue
            if "noqa" in "".join(rows[node.lineno - 1:node.end_lineno]):
                continue
            for alias in node.names:
                top = (alias.asname or alias.name).split(".")[0]
                if top != "*" and top not in seen:
                    unused.add(f"{where(path, node.lineno)}  {top}")
    assert not unused, report("imports never used:", sorted(unused))


def _imported_modules(node: ast.AST) -> list[str]:
    """Absolute module names an import statement loads; none for a relative one."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        return [node.module]
    return []


def test_every_package_import_resolves():
    """Imports inside function bodies included: those fail only when called."""
    sys.path.insert(0, str(REPO))
    missing = []
    for path in scanned_files():
        for node in ast.walk(parse(path)):
            for module in _imported_modules(node):
                if module.split(".")[0] not in CHECKED_PACKAGES:
                    continue
                if importlib.util.find_spec(module) is None:
                    missing.append(f"{where(path, node.lineno)} imports {module}")
    assert not missing, report("imports of modules that do not exist:", missing)
