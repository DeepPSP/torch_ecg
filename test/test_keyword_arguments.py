"""No call passes a keyword that misspells a parameter of the callee.

A callee with ``**kwargs`` takes any keyword without a word. A misspelled
one (``dropout`` for ``dropouts``) leaves the setting at its default, and
nothing reports it: the call runs, the test that makes it passes, and the
line counts as covered. Two tests of the building blocks passed
``dropout=`` for four years that way.

This test reads the sources of the package, the tests and the benchmarks,
without importing them, and lists the calls whose keyword is not a
parameter of the callee but is close to the name of one. A keyword that
the callee reads from ``kwargs`` by name is left alone.
"""

import ast
import pathlib
from typing import Dict, List, Optional, Tuple

_ROOT = pathlib.Path(__file__).parents[1]
_ROOTS = ("torch_ecg", "test", "benchmarks")
_MIN_LENGTH = 4  # below it, "close" says too little: `fs` is close to any word of two letters
_TREES: Dict[pathlib.Path, ast.Module] = {}


def _levenshtein(a: str, b: str, limit: int = 2) -> bool:
    """Whether `a` and `b` differ by at most `limit` edits."""
    if abs(len(a) - len(b)) > limit:
        return False
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        if min(current) > limit:
            return False
        previous = current
    return previous[-1] <= limit


def _misspells(keyword: str, names: List[str]) -> Optional[str]:
    """The parameter of `names` that `keyword` misspells, if there is one."""
    if len(keyword) < _MIN_LENGTH:
        return None
    for name in names:
        singular = keyword.endswith("s") and keyword[:-1] == name
        ununderscored = keyword.replace("_", "") == name.replace("_", "")
        if singular or ununderscored or _levenshtein(keyword, name):
            return name
    return None


def _module_file(module: str) -> Optional[pathlib.Path]:
    """File of the module named `module`, if it is one of this repository."""
    parts = module.split(".")
    if parts[0] not in _ROOTS:
        return None
    base = _ROOT.joinpath(*parts)
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _absolute_module(module: Optional[str], level: int, file: pathlib.Path) -> Optional[str]:
    """Absolute name of the module of an import with `level` leading dots."""
    if level == 0:
        return module
    package = list(file.relative_to(_ROOT).with_suffix("").parts[:-1])
    if level - 1 > len(package):
        return None
    prefix = package[: len(package) - (level - 1)]
    return ".".join(prefix + ([module] if module else []))


def _tree(file: pathlib.Path) -> ast.Module:
    if file not in _TREES:
        _TREES[file] = ast.parse(file.read_text(encoding="utf-8"))
    return _TREES[file]


def _definition(name: str, file: pathlib.Path, seen: Tuple[pathlib.Path, ...] = ()) -> Optional[ast.AST]:
    """Node that defines `name` in the module of `file`, following re-exports."""
    if file in seen:
        return None
    tree = _tree(file)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return node
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            module = _absolute_module(node.module, node.level, file)
            target = _module_file(module) if module else None
            if target is None:
                continue
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    found = _definition(alias.name, target, seen + (file,))
                    if found is not None:
                        return found
    return None


def _parameters(node: ast.AST) -> Tuple[List[str], bool]:
    """Names of the parameters of a function, or of the ``__init__`` of a class,
    and whether the callee takes ``**kwargs``."""
    if isinstance(node, ast.ClassDef):
        inits = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"]
        if not inits:
            return [], False
        node = inits[0]
    args = node.args  # type: ignore[attr-defined]
    names = [item.arg for item in args.posonlyargs + args.args + args.kwonlyargs]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names, args.kwarg is not None


def _bindings(tree: ast.AST, file: pathlib.Path) -> Dict[str, Tuple[str, pathlib.Path]]:
    """Names that `tree` binds to a definition or to a module of this repository."""
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _absolute_module(node.module, node.level, file)
            target = _module_file(module) if module else None
            if target is not None:
                for alias in node.names:
                    bound[alias.asname or alias.name] = (alias.name, target)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                target = _module_file(alias.name)
                if target is not None:
                    bound[alias.asname or alias.name] = ("", target)
    return bound


def _callee(func: ast.AST, bound: Dict[str, Tuple[str, pathlib.Path]]) -> Optional[ast.AST]:
    """Definition of the function or class that `call` calls, if it can be found."""
    attrs = []
    while isinstance(func, ast.Attribute):
        attrs.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in bound:
        return None
    name, file = bound[func.id]
    for attr in reversed(attrs):
        if name:
            return None  # a method or an attribute of a definition
        if file.name == "__init__.py":
            nxt = file.parent / attr
        else:
            nxt = file.with_name(attr)
        file = nxt.with_suffix(".py") if nxt.with_suffix(".py").is_file() else nxt / "__init__.py"
        if not file.is_file():
            return None
        name = attr
    return _definition(name, file)


def _misspellings(tree: ast.AST, bound: Dict[str, Tuple[str, pathlib.Path]], label: str) -> List[str]:
    """Lines that report the misspelled keywords of the calls of `tree`."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = _callee(node.func, bound)
        if callee is None:
            continue
        names, takes_kwargs = _parameters(callee)
        if not takes_kwargs:
            continue  # Python refuses an unknown keyword itself
        read = [node_.value for node_ in ast.walk(callee) if isinstance(node_, ast.Constant) and isinstance(node_.value, str)]
        for keyword in node.keywords:
            if keyword.arg is None or keyword.arg in names or keyword.arg in read:
                continue  # a keyword the callee reads from its `kwargs` by name
            parameter = _misspells(keyword.arg, names)
            if parameter is not None:
                how = getattr(node.func, "id", None) or node.func.attr  # type: ignore[attr-defined]
                found.append(
                    f"{label}:{node.lineno}: `{keyword.arg}` is passed to `{how}`, " f"whose parameter is `{parameter}`"
                )
    return found


def test_the_detector_sees_a_misspelled_keyword():
    source = "from torch_ecg.models._nets import StackedLSTM\nStackedLSTM(input_size=3, hidden_sizes=[4], dropout=0.5)\n"
    file = _ROOT / "snippet.py"  # the imports of the snippet are absolute
    assert _misspellings(ast.parse(source), _bindings(ast.parse(source), file), "<snippet>") == [
        "<snippet>:2: `dropout` is passed to `StackedLSTM`, whose parameter is `dropouts`"
    ]
    # the keyword that the parameter names, a keyword read by name, and one far from any parameter
    source = "from torch_ecg.models._nets import StackedLSTM, MultiConv, SEBlock\nStackedLSTM(input_size=3, hidden_sizes=[4], dropouts=0.5)\nMultiConv(in_channels=3, out_channels=[4], filter_lengths=3, activation='relu')\nSEBlock(in_channels=3, reduction=2)\n"
    tree = ast.parse(source)
    assert _misspellings(tree, _bindings(tree, file), "<snippet>") == []
    assert _misspells("dropout", ["dropouts"]) == "dropouts"
    assert _misspells("hidden_size", ["hidden_sizes"]) == "hidden_sizes"
    assert _misspells("subsample_lengths", ["subsample_length"]) == "subsample_length"
    assert _misspells("activation", ["out_activation", "dropouts"]) is None
    assert _misspells("fs", ["fs_"]) is None


def test_no_misspelled_keyword_argument():
    offenders = []
    for root in _ROOTS:
        for file in sorted((_ROOT / root).rglob("*.py")):
            if "__pycache__" in file.parts:
                continue
            label = file.relative_to(_ROOT).as_posix()
            tree = _tree(file)
            offenders += _misspellings(tree, _bindings(tree, file), label)
    assert not offenders, "a keyword that the callee does not name, close to the name of a parameter:\n" + "\n".join(offenders)
