"""The python examples of the documentation must run as they are written.

The examples of a page build on one another, so they are run in order, in one
namespace, a page at a time in a fresh interpreter: a name that no example of
the page defines is an error, as it is for a reader who types them in.
Nothing of the machine leaks in: the examples run in an empty directory, with
empty cache and configuration directories and, unless the databases are
tested, without network.  The examples that need a database run under
``-m db`` only, each database being looked up where the tests of its reader
put it.  The examples that cannot run (signatures, a full training) are
listed below with the reason.  Every example, run or not, is checked for the
names of the package it refers to, and for the names it uses that no example
of its page defines.  An example that is not run has, in addition, its calls
to what the examples before it defined checked against their signatures.
"""

import ast
import builtins
import importlib
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import torch_ecg

_CWD = Path(__file__).absolute().parents[1]

# written by sphinx-gallery into the source tree when the documentation is built
_GENERATED = ("auto_examples", "sg_execution_times.rst")

_MD_BLOCK = re.compile(r"```python[ \t]*\n(.*?)```", re.S)
# a directive may be indented itself, e.g. in a list item
_RST_BLOCK = re.compile(r"^([ \t]*)\.\.\s+(?:code-block|sourcecode)::\s*python[ \t]*\n", re.M)
_RST_OPTION = re.compile(r"^\s+:[\w-]+:")
_PACKAGE_NAME = re.compile(r"\btorch_ecg(?:\.\w+)+")

# nothing listens there: a request made through it fails at once instead of hanging
_DEAD_PROXY = "http://127.0.0.1:9"

# examples that cannot run: the page, a text that picks the example out, and the reason
_NOT_RUN = {
    ("README.md", "forward(self, sig:Tensor"): "the signature of `AugmenterManager.forward`",
    ("README.md", "__init__(self, classes:Sequence[str]"): "the signature of `ECG_CRNN.__init__`",
    ("README.md", "evaluate(self, data_loader:DataLoader)"): "the signature of `BaseTrainer.evaluate`",
    ("README.md", "def __getitem__(self, index:int)"): "the body of `__getitem__` of the dataset classes",
    ("docs/source/tutorial.rst", "from_checkpoint("): "it needs the checkpoint of a trained model",
    ("docs/source/user_guide/data.rst", "reader.download()"): "it downloads the whole database",
    ("docs/source/user_guide/training.rst", "best = trainer.train()"): "it trains, on the database",
    ("torch_ecg/augmenters/README.md", "forward(self, sig:Tensor"): "the signature of `AugmenterManager.forward`",
    ("torch_ecg/components/README.md", "evaluate(self, data_loader:DataLoader)"): "the signature of `BaseTrainer.evaluate`",
    ("torch_ecg/models/README.md", "__init__(self, classes:Sequence[str]"): "the signature of `ECG_CRNN.__init__`",
}
# files whose examples are sessions with a reader and its outputs
_NOT_RUN_FILES = {
    "torch_ecg/databases/README.md": "a session with a reader, with its outputs",
}
# examples that need a database: the page, a text that picks the example out,
# the path written in the example, and where the tests of the reader put the database
_NEEDS_DB = {
    ("docs/source/user_guide/data.rst", "reader = CPSC2018("): ("~/data/cpsc2018", "sample-data/cpsc2018"),
    ("docs/source/user_guide/data.rst", "ds.persistence()"): ("~/data/cpsc2021", "sample-data/cpsc2021"),
    ("docs/source/user_guide/data.rst", "dl = DataLoader(ds, batch_size=32, shuffle=True"): (
        "~/data/cpsc2021",
        "sample-data/cpsc2021",
    ),
    ("docs/source/tutorial.rst", "reader = LUDB("): ("~/data/ludb", "tmp/test-db/ludb"),
    ("docs/source/tutorial.rst", "ds_train = LUDBDataset("): ("~/data/ludb", "tmp/test-db/ludb"),
    ("README.md", 'config.db_dir = "some/path/to/db"'): ("some/path/to/db", "sample-data/cinc2021"),
}


def _doc_files():
    """The pages of the documentation and the READMEs, without what a build generates."""
    source = _CWD / "docs" / "source"
    files = [p for p in source.rglob("*.rst") if not set(p.relative_to(source).parts).intersection(_GENERATED)]
    files += sorted((_CWD / "examples").glob("*.rst"))
    files += [_CWD / "README.md"] + sorted((_CWD / "torch_ecg").rglob("README.md"))
    return sorted(files)


def _blocks(path):
    """The python examples of a file: ``(line of the block, code)``, in order."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return [(text[: m.start(1)].count("\n") + 1, m.group(1)) for m in _MD_BLOCK.finditer(text)]
    lines = text.split("\n")
    blocks = []
    for m in _RST_BLOCK.finditer(text):
        # the example is indented deeper than its directive
        indent = len(m.group(1))

        def deeper(line):
            return len(line) - len(line.lstrip()) > indent

        pos = text[: m.end()].count("\n")
        while pos < len(lines) and (not lines[pos].strip() or _RST_OPTION.match(lines[pos])):
            # the options of the directive, and the blank line after them
            pos += 1
        body = []
        while pos < len(lines) and (not lines[pos].strip() or deeper(lines[pos])):
            body.append(lines[pos])
            pos += 1
        while body and not body[-1].strip():
            body.pop()
        blocks.append((text[: m.start()].count("\n") + 1, textwrap.dedent("\n".join(body))))
    return blocks


_FILES = {str(p.relative_to(_CWD)): p for p in _doc_files()}
_BLOCKS = {rel: _blocks(path) for rel, path in _FILES.items()}
_PAGES = [rel for rel in _FILES if _BLOCKS[rel]]
_DB_PAGES = sorted({page for page, _ in _NEEDS_DB})


def _handling(page):
    """How each example of a page is treated.

    ``None`` runs the example, ``"db"`` runs it with the databases only, and a
    reason is that of an example that is not run.  ``ValueError`` is raised
    when a text of the lists above picks out no example of the page, or more
    than one, or one that another list already treats.
    """
    blocks = _BLOCKS[page]
    if page in _NOT_RUN_FILES:
        return [_NOT_RUN_FILES[page]] * len(blocks)
    handling = [None] * len(blocks)

    def pick_out(marker):
        """The index of the one example of the page that contains `marker`."""
        hits = [idx for idx, (_, code) in enumerate(blocks) if marker in code]
        if len(hits) != 1:
            raise ValueError(f"`{marker}` picks out {len(hits)} examples of {page}, one expected")
        if handling[hits[0]] is not None:
            raise ValueError(f"the example at line {blocks[hits[0]][0]} of {page} is listed twice")
        return hits[0]

    for (page_, marker), reason in _NOT_RUN.items():
        if page_ == page:
            handling[pick_out(marker)] = reason
    for page_, marker in _NEEDS_DB:
        if page_ == page:
            handling[pick_out(marker)] = "db"
    return handling


def _databases_of(page):
    """The ``(path written in the example, directory of the repository)`` pairs of the databases a page needs."""
    return sorted({(written, where) for (page_, _), (written, where) in _NEEDS_DB.items() if page_ == page})


# runs the examples in order, in one namespace, and writes the outcome of each one to a file;
# an example that is not run has its calls to the names of the namespace checked against their signatures
_RUNNER = """
import ast, inspect, json, sys, traceback

def calls_that_do_not_bind(code, line, namespace):
    problems = []
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        function = namespace.get(node.func.id)
        if not callable(function) or inspect.isbuiltin(function):
            continue
        try:
            signature = inspect.signature(function)
        except (TypeError, ValueError):
            continue
        keywords = [keyword.arg for keyword in node.keywords]
        if None in keywords:
            continue  # a dictionary is unpacked into the call
        try:
            signature.bind(*[None] * len(node.args), **dict.fromkeys(keywords))
        except TypeError as error:
            problems.append("line %d: `%s(...)`: %s" % (line + node.lineno - 1, node.func.id, error))
    return problems

with open(sys.argv[1]) as f:
    examples = json.load(f)
namespace = {"__name__": "doc_example"}
outcome = []
for line, code, run in examples:
    if not run:
        try:
            outcome.append({"line": line, "status": "checked", "problems": calls_that_do_not_bind(code, line, namespace)})
        except SyntaxError:
            pass  # a signature, or a session with its outputs
        continue
    try:
        exec(compile(code, "<example at line %d>" % line, "exec"), namespace)
    except BaseException as error:
        frames = traceback.extract_tb(error.__traceback__)
        # the line of the example that raised, 1 for an example that does not even compile
        called = ([f.lineno for f in frames if f.filename.startswith("<example")] or [1])[-1]
        outcome.append({
            "line": line,
            "statement": line + called - 1,
            "status": "failed",
            "error": "%s: %s" % (type(error).__name__, error),
            # empty when the error was raised by this script itself, i.e. by compiling the example
            "where": "" if frames[-1].filename == "<string>" else "%s:%s" % (frames[-1].filename, frames[-1].lineno),
        })
        break
    outcome.append({"line": line, "status": "ran"})
with open(sys.argv[2], "w") as f:
    json.dump(outcome, f)
"""


def _plan(page, with_databases=False):
    """The examples of a page in order, each with whether it is run.

    An example that is not run, as one that needs a database while the databases are not tested,
    has its calls checked instead.
    """
    return [
        (line, code, how is None or (how == "db" and with_databases))
        for (line, code), how in zip(_BLOCKS[page], _handling(page))
    ]


def _is_python(code):
    """Whether an example can be parsed as Python."""
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _run_examples(plan, workdir, with_databases=False, timeout=300):
    """Run the examples of a plan in order in a fresh interpreter; the first failure as a text, or ``None``.

    The interpreter starts in `workdir`, with its home, cache and configuration directories under it.
    """
    home, cache, config = workdir / "home", workdir / "cache", workdir / "config"
    for directory in (home, cache, config):
        directory.mkdir(parents=True, exist_ok=True)
    given, outcome = workdir / "examples.json", workdir / "outcome.json"
    given.write_text(json.dumps(plan))
    # the coverage of the subprocesses is not collected, and its environment would start one
    env = {k: v for k, v in os.environ.items() if not k.startswith("COV_CORE_")}
    # with another HOME, the interpreter of the subprocess does not see the user site-packages
    env["PYTHONPATH"] = os.pathsep.join([str(_CWD)] + [p for p in sys.path if p])
    env["TORCH_ECG_CACHE_DIR"] = str(cache)
    env["HOME"] = env["USERPROFILE"] = str(home)
    env["XDG_CACHE_HOME"], env["XDG_CONFIG_HOME"] = str(cache), str(config)
    if not with_databases:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            env[key] = _DEAD_PROXY
        env["NO_PROXY"] = env["no_proxy"] = ""
    try:
        process = subprocess.run(
            [sys.executable, "-c", _RUNNER, str(given), str(outcome)],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"the examples did not finish within {timeout} s"
    if not outcome.exists():
        return f"the interpreter exited with the status {process.returncode} before the end\n{process.stderr[-2000:]}"
    results = json.loads(outcome.read_text())
    for result in results:
        if result["status"] == "failed":
            failure = f"the statement at line {result['statement']} failed\n{result['error']}"
            if result["where"]:
                failure += f"\nraised at {result['where']}"
            return f"{failure}\n{process.stderr[-2000:]}" if process.stderr.strip() else failure
    problems = [problem for result in results if result["status"] == "checked" for problem in result["problems"]]
    if problems:
        return "an example that is not run calls in a way its signature refuses:\n" + "\n".join(problems)
    return None


class _Names(ast.NodeVisitor):
    """Collects the names an example binds, in a scope of its own included, and the names it reads."""

    def __init__(self):
        self.bound, self.read, self.star_import = set(), set(), False

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.bound.add(node.id)
        else:
            self.read.add(node.id)
        self.generic_visit(node)

    def visit_arg(self, node):
        self.bound.add(node.arg)
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            self.bound.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.star_import = True
            else:
                self.bound.add(alias.asname or alias.name)

    def visit_Global(self, node):
        self.read.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_ExceptHandler(self, node):
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)

    def visit_MatchMapping(self, node):
        if node.rest:
            self.bound.add(node.rest)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.bound.add(node.name)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef


def _undefined_names(blocks):
    """The names the examples read, that neither they, nor the examples before them on the page, nor Python define.

    An example that is not valid Python is left alone: the test that runs the examples reports it.
    """
    defined = set(dir(builtins)) | {"__name__"}
    problems = []
    for line, code in blocks:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        names = _Names()
        names.visit(tree)
        for name in sorted(names.read - names.bound - defined):
            problems.append(f"line {line}: `{name}` is defined by no example of the page")
        if names.star_import:
            break  # anything may come out of a star import
        defined |= names.bound
    return problems


def _unresolved_names(code):
    """The names of the package that an example refers to and that do not exist."""
    unresolved = []
    for name in sorted(set(_PACKAGE_NAME.findall(code))):
        obj, dotted = torch_ecg, "torch_ecg"
        for part in name.split(".")[1:]:
            dotted = f"{dotted}.{part}"
            try:
                obj = getattr(obj, part)
            except AttributeError:
                try:
                    obj = importlib.import_module(dotted)
                except ImportError:
                    unresolved.append(name)
                    break
    return unresolved


@pytest.mark.parametrize("page", _PAGES)
def test_docs_examples_are_consistent(page):
    """Every example refers to names of the package that exist, and uses no name that no example of its page defines."""
    blocks = _BLOCKS[page]
    try:
        _handling(page)
    except ValueError as error:
        pytest.fail(str(error))
    problems = []
    for line, code in blocks:
        for name in _unresolved_names(code):
            problems.append(f"line {line}: `{name}` does not exist")
    if page not in _NOT_RUN_FILES:
        problems += _undefined_names(blocks)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("page", _PAGES)
def test_docs_examples_run(page, tmp_path):
    """The examples of a page run as written; of those left out, the calls fit their signatures.

    Left out are the examples that need a database, and those listed as not runnable.
    """
    plan = _plan(page)
    if not any(run for _, _, run in plan) and not any(_is_python(code) for _, code, run in plan if not run):
        pytest.skip("every example of the page needs a database, or is listed as not runnable")
    failure = _run_examples(plan, tmp_path)
    assert failure is None, failure


@pytest.mark.db
@pytest.mark.parametrize("page", _DB_PAGES)
def test_docs_examples_with_databases(page, tmp_path):
    """The examples of a page run as written, each database being where the tests of its reader put it."""
    needed = _databases_of(page)
    missing = [where for _, where in needed if not (_CWD / where).is_dir()]
    if missing:
        pytest.skip(f"{' and '.join(missing)} not found: the tests of the reader download it")
    for written, where in needed:
        # a path of the example that starts with `~` is under the home of the subprocess, a relative one under its directory
        link = (tmp_path / "home" if written.startswith("~") else tmp_path) / written.lstrip("~/")
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(_CWD / where, target_is_directory=True)
    failure = _run_examples(_plan(page, with_databases=True), tmp_path, with_databases=True, timeout=900)
    assert failure is None, failure
