"""
The subject information that `CPSC2018` reads from a record, read from a copy of a sample record of the repository.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import shutil
from pathlib import Path

import pytest

from torch_ecg.databases import CPSC2018

SAMPLE = Path(__file__).absolute().parents[2] / "sample-data" / "cpsc2018"
REC = "A1980"


@pytest.fixture()
def reader(tmp_path):
    """A reader on a folder with the one record, and without the labels, which the reader does without here."""
    shutil.copy(SAMPLE / f"{REC}.mat", tmp_path / f"{REC}.mat")
    with pytest.warns(RuntimeWarning, match="Annotation file not found"):
        return CPSC2018(tmp_path, verbose=0)


def test_get_subject_info_returns_the_requested_items(reader):
    """`items` picks what comes back; an item that the record does not have is left out, and without `items` come age and sex."""
    info = reader.get_subject_info(REC)
    assert info.keys() == {"age", "sex"}
    assert reader.get_subject_info(0, items=["age"]).keys() == {"age"}
    assert reader.get_subject_info(REC, items=["sex", "age"]) == info
    assert reader.get_subject_info(REC, items=["age", "weight"]).keys() == {"age"}
    assert reader.get_subject_info(REC, items=[]) == info
