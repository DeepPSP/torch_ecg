"""The AHA statement tables must not depend on the pandas downcasting option.

The AHA aux-data tables are parsed at import time with ``ffill`` on
object-dtype columns.  On pandas < 3.1 the module enables
``future.no_silent_downcasting`` around the parsing and restores the user's
value afterwards; on pandas >= 3.1 the option itself is deprecated and the
module leaves it untouched.  That version gate is safe only if the parsed
tables are the same either way, which is what these tests pin down.

The tables are module-level state, so every regime below is imported in a
fresh subprocess.

The second topic is the bundled list of PhysioNet databases: the readers
check their database name against it when they are created.
"""

import logging
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
from pandas.testing import assert_frame_equal

from torch_ecg.databases.aux_data import get_physionet_dbs

_CWD = Path(__file__).absolute().parents[1]

# see test_home_cache.py for why the parent's import path is passed through
_PYTHONPATH = os.pathsep.join(p for p in sys.path if p)

_OPTION = "future.no_silent_downcasting"

# the PhysioNet/CinC Challenge databases are projects of their own on
# physionet.org; they are not part of the database index the bundled list
# was taken from
_CHALLENGE_DATABASES = ("challenge-2017", "challenge-2018", "challenge-2020", "challenge-2021")

# parses the tables under one regime and pickles them together with the
# value of the option before and after the import
#   plain   : untouched import
#   user_on : the option is turned on by the user before the import
#   forced  : pandas reports a 2.x version, so the module takes its
#             pandas-2 branch whatever version is installed
_PARSE = """
import pickle, sys, warnings

out, regime = sys.argv[1], sys.argv[2]
warnings.simplefilter("ignore")  # the option is deprecated on pandas >= 3.1

import pandas as pd

before = pd.get_option("future.no_silent_downcasting")
if regime == "user_on":
    pd.set_option("future.no_silent_downcasting", True)
elif regime == "forced":
    pd.__version__ = "2.3.3"

import torch_ecg.databases.aux_data.aha as aha

with open(out, "wb") as f:
    pickle.dump(
        {
            "tables": {k: v for k, v in vars(aha).items() if k.startswith("df_")},
            "before": before,
            "after": pd.get_option("future.no_silent_downcasting"),
        },
        f,
    )
"""


def _parse(regime, tmp_path):
    out = tmp_path / f"{regime}.pkl"
    result = subprocess.run(
        [sys.executable, "-c", _PARSE, str(out), regime],
        capture_output=True,
        text=True,
        cwd=str(_CWD),
        env={**os.environ, "PYTHONPATH": _PYTHONPATH},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return pickle.loads(out.read_bytes())


def test_tables_independent_of_downcasting_option(tmp_path):
    """The parsed tables are identical with the option off, on, and set by
    the module's pandas-2 branch (values and dtypes)."""
    regimes = {regime: _parse(regime, tmp_path) for regime in ("plain", "user_on", "forced")}
    tables = regimes["plain"]["tables"]
    assert len(tables) == 7
    for name, df in tables.items():
        for regime in ("user_on", "forced"):
            assert_frame_equal(regimes[regime]["tables"][name], df, check_dtype=True)


def test_user_option_survives_import(tmp_path):
    """Whatever the user set before importing is still in effect afterwards,
    whichever branch the module takes."""
    for regime in ("plain", "user_on", "forced"):
        result = _parse(regime, tmp_path)
        expected = True if regime == "user_on" else result["before"]
        assert result["after"] == expected, regime


def test_forward_filled_grouping_columns(tmp_path):
    """The forward fill does what the option could have disturbed: the
    grouping columns are complete and consistent."""
    tables = _parse("plain", tmp_path)["tables"]

    df_primary = tables["df_primary_statements"]
    assert not df_primary[["CategoryCode", "Category"]].isna().any().any()
    # every category keeps exactly one code, including the rows written as
    # `,,code,description` in the table literal
    assert (df_primary.groupby("Category")["CategoryCode"].nunique() == 1).all()
    assert df_primary["Code"].is_unique

    assert not tables["df_secondary_statements"][["Group"]].isna().any().any()
    assert not tables["df_modifiers"][["Category"]].isna().any().any()
    assert not tables["df_comparison_statements"][["Code", "Statement", "Criteria"]].isna().any().any()


def test_import_does_not_warn_about_downcasting_option():
    """No deprecation warning about the option is emitted at import (the
    original symptom on pandas >= 3.1)."""
    result = subprocess.run(
        [sys.executable, "-W", "always", "-c", "import torch_ecg"],
        capture_output=True,
        text=True,
        cwd=str(_CWD),
        env={**os.environ, "PYTHONPATH": _PYTHONPATH},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert _OPTION not in result.stderr


def test_bundled_physionet_list():
    """The bundled list loads with its two columns, without missing values,
    and covers the challenge databases read by the library."""
    db_list = get_physionet_dbs()
    assert list(db_list.columns) == ["db_name", "db_description"]
    assert not db_list.isna().any().any()
    for name in _CHALLENGE_DATABASES:
        assert name in set(db_list["db_name"])


def test_challenge_reader_knows_its_database(caplog):
    """Creating a reader of a challenge database neither warns that the
    database is missing from the list, nor leaves the download URL unset.
    Both happened while the list lacked the challenge databases."""
    sample_dir = _CWD.parent / "sample-data" / "cinc2021"
    if not sample_dir.is_dir():
        pytest.skip("sample data not available")

    from torch_ecg.databases import CINC2021

    with caplog.at_level(logging.WARNING):
        reader = CINC2021(sample_dir, verbose=0)
        # positive control: a record of the very same logger is captured
        reader.logger.warning("probe-sentinel-record")
    assert "probe-sentinel-record" in caplog.text
    assert not [record for record in caplog.records if "database list" in record.getMessage()]

    assert reader.db_name in set(reader.df_all_db_info["db_name"])
    assert reader.url_ is not None
