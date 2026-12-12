# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
from pathlib import Path

import pydata_sphinx_theme  # noqa: F401

project_root = Path(__file__).resolve().parents[2]
docs_root = Path(__file__).resolve().parents[0]

sys.path.insert(0, str(project_root))


# -- Project information -----------------------------------------------------

project = "torch-ecg"
copyright = "2021, WEN Hao, KANG Jingsu"
author = "WEN Hao, KANG Jingsu"

# The full version, including alpha/beta/rc tags
from torch_ecg.version import __version__ as version  # noqa: E402

release = version

today_fmt = "%Y/%m/%d"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    # "recommonmark",
    # 'sphinx.ext.autosectionlabel',
    "sphinx_emoji_favicon",
    # "sphinx_toolbox.collapse",  # replaced by dropdown of sphinx_design
    # "numpydoc",
    "sphinxcontrib.tikz",
    "sphinxcontrib.bibtex",
]

# Executable examples gallery (sphinx-gallery).  Conditionally enabled:
# archived tags in the multiversion site have no `examples/` directory, and
# sphinx-gallery fails the build at the gallery-header check when the
# examples directory is absent.  The directory, the `auto_examples/index`
# toctree entry in index.rst, and this block enter and leave the tree
# together.
if (project_root / "examples").is_dir():
    from sphinx_gallery.sorting import ExplicitOrder

    extensions.append("sphinx_gallery.gen_gallery")
    sphinx_gallery_conf = {
        "examples_dirs": ["../../examples"],  # repo root
        "gallery_dirs": ["auto_examples"],
        "filename_pattern": "/plot_",  # only plot_-prefixed files are collected and executed
        # the examples are listed in the order of the workflow; the default
        # sorting (by number of code lines) does not follow it.  Examples not
        # listed here are appended at the end
        "within_subsection_order": ExplicitOrder(
            [
                "plot_read_ecg.py",
                "plot_preprocess.py",
                "plot_augmenters.py",
                "plot_dataset.py",
                "plot_models.py",
                "plot_train_tiny.py",
                "*",
            ]
        ),
        # resolved against the process working directory (docs/), not the
        # source directory, hence the absolute path
        "default_thumb_file": str(docs_root / "_static" / "images" / "ecg_thumb.png"),
        # a failed example generates its page with the traceback but does not
        # turn the build red
        "only_warn_on_example_error": True,
        "min_reported_time": 10,
        # light examples run in parallel (joblib); training examples must
        # opt out via `# sphinx_gallery_parallel = False` in their header
        "parallel": 2,
    }

bibtex_bibfiles = [str(docs_root / "references.bib")]
bibtex_bibliography_header = ".. rubric:: References"
bibtex_footbibliography_header = bibtex_bibliography_header

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
    "wfdb": ("https://wfdb.readthedocs.io/en/latest/", None),
    # "biosppy": ("https://biosppy.readthedocs.io/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

autodoc_default_options = {
    "show-inheritance": True,
}

html_context = {
    "display_github": True,  # Integrate GitHub
    "github_user": "DeepPSP",  # Username
    "github_repo": "torch_ecg",  # Repo name
    "github_version": "master",  # Version
    "conf_py_path": "docs/source/",  # Path in the checkout to the docs root
}

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# html_sidebars = {"*": ["versions.html"]}

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# Napoleon settings
napoleon_custom_sections = [
    "ABOUT",
    "ISSUES",
    "Usage",
    "Citation",
    "TODO",
    "Version history",
    "Pipeline",
]
# napoleon_custom_section_rename = False # True is default for backwards compatibility.


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "pydata_sphinx_theme"
html_logo = "_static/images/deep-psp-logo.png"
html_sidebars = {"index": ["search-button-field"], "**": ["search-button-field", "sidebar-nav-bs"]}
html_theme_options = {
    "collapse_navigation": False,
    "header_links_before_dropdown": 6,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/DeepPSP/torch_ecg",
            "icon": "fa-brands fa-github",
        },
    ],
    "logo": {
        "text": "torch-ecg",
    },
    "navbar_start": ["navbar-logo"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": [],
    "secondary_sidebar_items": ["page-toc"],
}

# The version switcher of the theme, for the multi-version site
# (docs/build_docs.py), which sets DOCS_VERSION_MATCH to the entry of the
# version list that is built.  The pages load the list (`versions.json`) in
# the browser, with addresses relative to the root of the site, so that no
# address of the site enters the build; js/versions.js completes them into
# addresses relative to the page.  The theme resolves a relative `json_url`
# against the directory of the version, so the list sits next to the pages of
# every directory, written by docs/build_docs.py after the builds: it is not
# in the source directory here, hence `check_switcher`.  A plain `make html`
# leaves the variable unset, and the pages carry no switcher.
_version_match = os.environ.get("DOCS_VERSION_MATCH")
if _version_match:
    html_theme_options["navbar_end"].insert(0, "version-switcher")
    html_theme_options["switcher"] = {
        "json_url": "versions.json",
        "version_match": _version_match,
    }
    html_theme_options["check_switcher"] = False
    # The pages that are not of the latest release say so in a banner, with a
    # link to the same page in that release (the entry marked `preferred`).
    html_theme_options["show_version_warning_banner"] = True

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# These paths are either relative to html_static_path
# or fully qualified paths (eg. https://...)
html_css_files = [
    "css/custom.css",
]

master_doc = "index"

emoji_favicon = ":beating_heart:"


def setup(app):
    # app.add_config_value(
    #     "recommonmark_config",
    #     {
    #         "url_resolver": lambda url: github_doc_root + url,  # noqa: F821
    #         "auto_toc_tree_section": "Contents",
    #     },
    #     True,
    # )
    # app.add_transform(AutoStructify)
    app.add_css_file("css/custom.css")
    app.add_css_file("css/codeblock.css")
    app.add_js_file("js/codeblock.js")
    if _version_match:
        # for the links of the version switcher and of its banner; see above
        app.add_js_file("js/versions.js")


latex_documents = [
    (
        master_doc,
        f"{project}.tex",
        f"{project} Documentation",
        author,
        "manual",
    ),
]

# https://sphinxcontrib-bibtex.readthedocs.io/en/latest/usage.html#latex-backend-fails-with-citations-in-figure-captions
latex_elements = {"preamble": r"""
        % make phantomsection empty inside figures
        \usepackage{etoolbox}
        \AtBeginEnvironment{figure}{\renewcommand{\phantomsection}{}}
    """}

man_pages = [(master_doc, project, f"{project} Documentation", [author], 1)]

texinfo_documents = [
    (
        master_doc,
        project,
        f"{project} Documentation",
        author,
        project,
        "ECG Deep Learning Framework Implemented using PyTorch.",
        "Miscellaneous",
    ),
]

numfig = False

linkcheck_ignore = [
    r"https://doi.org/*",  # 418 Client Error
    r"https://stackoverflow.com/questions/",  # 403 Client Error: Forbidden (anti-bot ?)
    # 403 Client Error as well: the pages open in a browser, the hosts
    # refuse the link checker.  A slash or the end of the address, so that
    # the bare address of a host counts too.
    r"https://d2l\.ai(/|$)",
    r"https://dsp\.stackexchange\.com(/|$)",
    r"https://www\.mayoclinic\.org(/|$)",
]

# The pages of the torch documentation under docs.pytorch.org/docs/stable/
# are stubs that forward to the page of the released version with a script,
# which keeps the anchor but leaves no anchor for the link checker to find.
# The page is still requested; only its anchor is not looked for.
linkcheck_anchors_ignore_for_url = [
    r"https://docs\.pytorch\.org/docs/stable/",
]

linkcheck_request_headers = {
    "*": {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:100.0) Gecko/20100101 Firefox/100.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    }
}
