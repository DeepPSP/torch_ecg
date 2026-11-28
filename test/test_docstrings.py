"""The docstrings must render on every supported Python version.

The way the interpreter stores a docstring changed in Python 3.13 (the compiler
dedents it), so code that joins or parses docstrings has to cope with both
layouts.  The documentation is generated on one pinned Python version only;
this test puts every docstring of the package through the conversion done for
the documentation (``sphinx.ext.napoleon``) on each version of the test matrix.
"""

import importlib
import inspect
import pkgutil
import re

import pytest

import torch_ecg

# numpy-style section headers that sphinx.ext.napoleon converts by default
_SECTION = re.compile(
    r"^(Parameters|Returns|Yields|Receives|Other Parameters|Raises|Warns|Warnings|See Also|Notes|References|Examples|Attributes|Methods)\s*$",
    re.IGNORECASE,
)
_UNDERLINE = re.compile(r"^\s*[=`:'\"~^_*+#<>-]{3,}\s*$")


def _docstrings():
    """The docstrings of the functions, classes, and methods defined in the package,
    with their qualified names."""
    found = set()

    def visit(obj, name):
        if id(obj) in found:
            return
        found.add(id(obj))
        doc = getattr(obj, "__doc__", None)
        if isinstance(doc, str):
            yield name, doc
        if inspect.isclass(obj):
            for attr, member in vars(obj).items():
                if getattr(member, "__module__", "").startswith("torch_ecg.") and (
                    inspect.isfunction(member) or inspect.isclass(member)
                ):
                    yield from visit(member, f"{name}.{attr}")

    for info in pkgutil.walk_packages(torch_ecg.__path__, "torch_ecg."):
        try:
            module = importlib.import_module(info.name)
        except Exception:  # a module with unmet optional dependencies
            continue
        yield from visit(module, info.name)
        for attr, member in vars(module).items():
            if getattr(member, "__module__", "").startswith("torch_ecg.") and (
                inspect.isfunction(member) or inspect.isclass(member)
            ):
                yield from visit(member, f"{info.name}.{attr}")


def test_docstrings_are_parsed_by_napoleon():
    """No docstring keeps a numpy-style section header after the conversion done
    for the documentation, whatever the way the interpreter stores it."""
    napoleon = pytest.importorskip("sphinx.ext.napoleon")
    prepare_docstring = pytest.importorskip("sphinx.util.docstrings").prepare_docstring
    config = napoleon.Config()

    def unconverted(doc):
        try:
            lines = napoleon.GoogleDocstring(napoleon.NumpyDocstring(prepare_docstring(doc), config).lines(), config).lines()
        except Exception as e:
            return [f"{type(e).__name__}: {e}"]
        return [
            lines[i].strip()
            for i in range(len(lines) - 1)
            if _SECTION.match(lines[i].strip()) and _UNDERLINE.match(lines[i + 1])
        ]

    docs = dict(_docstrings())
    assert len(docs) > 500, len(docs)
    leftovers = {name: sections for name, doc in docs.items() if (sections := unconverted(doc))}
    assert not leftovers, f"section headers that the documentation does not recognise: {leftovers}"
