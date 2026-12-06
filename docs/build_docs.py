"""Build the documentation of several versions into one directory tree.

``latest`` is built from the working tree and every version declared in
``versions.yaml`` from its tag, in the layout of the GitHub Pages site::

    pages/
    ├── index.html      redirects to latest/
    ├── 404.html        for the addresses that resolve to nothing
    ├── objects.inv     the inventory of latest/, at its old address as well
    ├── versions.json   the list of versions
    ├── .nojekyll
    ├── api/            the pages of latest/ once more, as redirects to them
    │   └── models.html
    ├── latest/
    │   ├── versions.json
    │   └── api/
    │       └── versions.json
    └── v0.0.33/

A released version is built in a temporary worktree of its tag, with the
configuration of the working tree (``SHARED_FILES``), so that it gets the
current build fixes and the version switcher of the theme.

The pages of ``latest`` are written once more at the root of the site,
each as a redirect to itself in ``latest/``: they were the pages of the
site there before, links to them are still around, and Read the Docs,
the former host of the documentation, sends its addresses there.
``404.html`` is what GitHub Pages shows for the addresses that resolve
to nothing; it finds the root of the site in the browser, by the list of
versions.  Another host shows it only when told to.

The pages load the list of versions (``versions.json``, in the browser),
whose addresses are relative to the root of the site; ``js/versions.js`` of
conf.py completes them into addresses relative to the page.  No address of
the site enters the build, and the same tree is served from GitHub Pages,
from a mirror, or from a local directory.  The theme loads the list from
``json_url`` of conf.py, which is relative as well and resolved against the
directory of the version, or against the page where its address ends with a
slash; so the list is written next to the pages of every directory.

Usage::

    python build_docs.py [--output DIR] [--latest-only]

``--latest-only`` builds the working tree alone, as the pull-request builds
of CI do.  The options in the environment variable ``SPHINXOPTS`` are passed
on to every build.  A released version that fails to build is left out with
a warning and is not listed in ``versions.json``; the build of ``latest``
must succeed.

``make html`` still builds the working tree alone into ``build/html``,
without the switcher.

"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

DOCS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = DOCS_ROOT.parent
OUTPUT_DEFAULT = DOCS_ROOT / "pages"
# the worktrees of the released versions go into the ignored build directory
WORKTREE_PARENT = DOCS_ROOT / "build"
# what a released version takes from the working tree rather than from its tag:
# the configuration, and the script of the version switcher that it adds
SHARED_FILES = ["docs/source/conf.py", "docs/source/_static/js/versions.js"]
# Every page written below starts with this line, by which the redirects of a
# previous build are told apart from whatever else is in the output directory
MARKER = "<!-- written by docs/build_docs.py -->\n"
REDIRECT_PAGE = MARKER + """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>torch-ecg documentation</title>
  <script>
    // The documentation of the master branch is in latest/.
    window.location.replace("latest/");
  </script>
  <noscript><meta http-equiv="refresh" content="0; url=latest/"></noscript>
</head>
<body>
  <p>The documentation is at <a href="latest/">latest/</a>.</p>
</body>
</html>
"""
# The script comes first and takes the anchor of the address along, which the
# refresh of `noscript` does not.
PAGE_REDIRECT = MARKER + """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="robots" content="noindex">
  <title>torch-ecg documentation</title>
  <script>
    // The page is in latest/, one directory per version.
    window.location.replace("{target}" + location.hash);
  </script>
  <noscript><meta http-equiv="refresh" content="0; url={target}"></noscript>
</head>
<body>
  <p>This page has moved to <a href="{target}">{page}</a>.</p>
</body>
</html>
"""
NOT_FOUND_PAGE = MARKER + """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex">
  <title>Page not found · torch-ecg documentation</title>
  <style>
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      font-family: system-ui, sans-serif;
      line-height: 1.6;
    }
    main {
      max-width: 36rem;
      padding: 1.5rem;
    }
    code {
      font-size: 0.9em;
      overflow-wrap: anywhere;
    }
    @media (prefers-color-scheme: dark) {
      body { background: #212529; color: #dee2e6; }
      a { color: #6ea8fe; }
    }
  </style>
</head>
<body>
  <main>
    <h1>Page not found</h1>
    <p id="message"></p>
    <p><a id="documentation" hidden>Go to the documentation</a></p>
    <noscript>
      <p>The documentation is in the <code>latest/</code> directory at the root of this site.</p>
    </noscript>
  </main>
  <script>
    // The host serves this page in place of any address that resolves to nothing,
    // at that address.  So the root of the site is looked for from there: it is
    // the outermost directory that holds the list of versions.
    const directories = location.pathname.split("/").slice(0, -1);
    const message = document.getElementById("message");
    const address = document.createElement("code");
    address.textContent = location.pathname;
    message.append("There is no page at ", address, ".");
    const found = directories.map((directory, n) =>
      fetch(`${directories.slice(0, n + 1).join("/")}/versions.json`, {method: "HEAD"}).then((response) => response.ok)
    );
    Promise.all(found)
      .then((found) => {
        const n = found.indexOf(true);
        if (n !== -1) {
          document.getElementById("documentation").href = `${directories.slice(0, n + 1).join("/")}/latest/`;
          document.getElementById("documentation").hidden = false;
        }
      })
      .catch(() => {});
  </script>
</body>
</html>
"""


def run(cmd, cwd=None, env=None, check=True):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, check=check)


def build(version, tree_root, output_dir):
    """Build the documentation of one version from the tree at ``tree_root``."""
    # the entry of versions.json that is built, by which the page knows its own version
    env = os.environ.copy()
    env["DOCS_VERSION_MATCH"] = version.removeprefix("v")
    # autodoc imports the package of the tree that is built, not the installed one
    python_path = [str(tree_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    out_dir = output_dir / version
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    sphinx_opts = shlex.split(os.environ.get("SPHINXOPTS", ""))
    run(
        [sys.executable, "-m", "sphinx", "-b", "html", *sphinx_opts, tree_root / "docs" / "source", out_dir],
        cwd=tree_root / "docs",
        env=env,
    )


def remove_worktree(worktree):
    """Drop the worktree at ``worktree``, e.g. one left behind by an aborted build."""
    if worktree.exists():
        run(["git", "worktree", "remove", "--force", worktree], cwd=REPO_ROOT, check=False)
        shutil.rmtree(worktree, ignore_errors=True)
    run(["git", "worktree", "prune"], cwd=REPO_ROOT, check=False)


def build_release(version, tag, output_dir):
    """Build a released version in a temporary worktree of its tag."""
    worktree = WORKTREE_PARENT / f"release-{version}"
    remove_worktree(worktree)
    run(["git", "worktree", "add", "--detach", worktree, tag], cwd=REPO_ROOT)
    try:
        for path in SHARED_FILES:
            (worktree / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / path, worktree / path)
        build(version, worktree, output_dir)
    finally:
        remove_worktree(worktree)


def write_redirect(output_dir):
    (output_dir / "index.html").write_text(REDIRECT_PAGE, encoding="utf-8")
    # what GitHub Pages shows for the addresses that resolve to nothing
    (output_dir / "404.html").write_text(NOT_FOUND_PAGE, encoding="utf-8")
    # keep GitHub Pages from running Jekyll, which would drop the `_static` directories
    (output_dir / ".nojekyll").touch()


def is_written_here(path):
    """Whether the file at ``path`` is a page written by this script."""
    try:
        with path.open("rb") as file:
            return file.read(len(MARKER)) == MARKER.encode("utf-8")
    except OSError:
        return False


def remove_redirect_pages(output_dir, keep):
    """Remove the redirects of a previous build, so that none of them leads to a page that is gone.

    Only the pages written here are removed, and the directories left empty;
    whatever else is in the output directory stays.
    """
    for top in sorted(output_dir.iterdir()):
        if top.name in keep:
            continue
        if top.is_dir():
            # below first, so that the directories left empty go too
            for directory, _, names in os.walk(top, topdown=False):
                for name in names:
                    path = Path(directory) / name
                    if is_written_here(path):
                        path.unlink()
                if not any(Path(directory).iterdir()):
                    Path(directory).rmdir()
        elif is_written_here(top):
            top.unlink()


def write_redirect_pages(output_dir):
    """Write a redirect to each page of ``latest`` at its old address, at the root of the site.

    The old address of a page is relative to the page, like the list of
    versions, so that the redirects hold no address of the site either.
    """
    latest = output_dir / "latest"
    for page in sorted(latest.rglob("*.html")):
        if "_static" in page.parts:
            continue  # the files copied verbatim, not pages
        if page == latest / "index.html":
            continue  # the root of the site redirects to it already
        path = page.relative_to(latest)
        # from the directory of the old address up to the root of the site, where `latest` is
        target = "../" * (len(path.parts) - 1) + f"latest/{path.as_posix()}"
        redirect = output_dir / path
        redirect.parent.mkdir(parents=True, exist_ok=True)
        redirect.write_text(PAGE_REDIRECT.format(target=target, page=f"latest/{path.as_posix()}"), encoding="utf-8")
    # for the documentation builders that link to the pages through the inventory, at its old address
    shutil.copy2(latest / "objects.inv", output_dir / "objects.inv")


def write_versions_json(output_dir, releases, built):
    """List the versions that were built, for the switcher of the theme.

    The addresses are relative to the root of the site.  The theme appends
    the path of the page to them and lets the browser resolve the result
    against the page, which ``js/versions.js`` of conf.py completes with the
    path from the page up to the root of the site.  The theme loads the list
    from ``json_url`` of conf.py, which is relative as well and resolved
    against the directory of the version, or against the page where its
    address ends with a slash; so the same list is written next to the pages
    of every directory, and in the root of the site for reference.
    """
    entries = [{"name": "latest", "version": "latest", "url": "latest/"}]
    for name, _ in reversed(releases):  # the newest release first
        if name in built:
            version = name.removeprefix("v")
            entries.append({"name": version, "version": version, "url": f"{name}/"})
    if len(entries) > 1:
        # the newest release, which the version banner of the theme points to
        entries[1]["preferred"] = True
    text = json.dumps(entries, indent=2) + "\n"

    directories = {output_dir}
    for name in built:
        # `_static` holds the files copied verbatim, not pages
        directories.update(path.parent for path in (output_dir / name).rglob("*.html") if "_static" not in path.parts)
    for directory in sorted(directories):
        (directory / "versions.json").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build the documentation of latest and of the released versions.")
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT, help="directory to build into (default: docs/pages)")
    parser.add_argument("--latest-only", action="store_true", help="build the working tree alone")
    args = parser.parse_args()
    # sphinx runs in the `docs/` directory of the tree it builds, so a relative
    # output directory has to be resolved here
    args.output = args.output.resolve()

    config = yaml.safe_load((DOCS_ROOT / "versions.yaml").read_text(encoding="utf-8")) or {}
    releases = []
    for name, entry in config.items():
        if (entry or {}).get("skip"):
            print(f"SKIP: {name} is skipped in versions.yaml", flush=True)
        else:
            releases.append((str(name), str((entry or {}).get("tag", name))))

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        build("latest", REPO_ROOT, args.output)
    except subprocess.CalledProcessError as err:
        sys.exit(f"latest failed to build (exit code {err.returncode})")

    built = ["latest"]
    for version, tag in ([] if args.latest_only else releases):
        print(f"=== {version} ({tag})", flush=True)
        try:
            build_release(version, tag, args.output)
        except subprocess.CalledProcessError:
            # do not publish a half-built version
            shutil.rmtree(args.output / version, ignore_errors=True)
            print(
                f"::warning title=Documentation version not built::{version} ({tag}) failed to build and is not published.",
                flush=True,
            )
        else:
            built.append(version)

    write_redirect(args.output)
    # what a repeated build leaves at the root of the output directory
    remove_redirect_pages(args.output, keep={"index.html", "404.html", "objects.inv", "versions.json", ".nojekyll", *built})
    write_redirect_pages(args.output)
    write_versions_json(args.output, releases, built)
    print(f"Built into {args.output}: {', '.join(built)}", flush=True)


if __name__ == "__main__":
    main()
