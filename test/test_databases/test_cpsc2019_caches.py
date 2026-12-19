"""
The list of records that `CPSC2019` keeps in the folder of the database,
read from a folder of empty files: the reader only looks for the files there.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import json

from torch_ecg.databases import CPSC2019

RECORDS = ["data_00001", "data_00002", "data_00003"]


def test_records_file_lists_the_records_of_the_folder_whatever_the_reader(tmp_path):
    """`records.json` lists the records that have both their data file and their reference file; a reader on a subsample leaves it as it is."""
    for rec in RECORDS + ["data_00004"]:
        (tmp_path / "data").mkdir(exist_ok=True)
        (tmp_path / "data" / f"{rec}.mat").touch()
    for rec in RECORDS:
        (tmp_path / "ref").mkdir(exist_ok=True)
        (tmp_path / "ref" / f"{rec.replace('data', 'R')}.mat").touch()
    # the fourth record has no reference file, so it is no record of the database
    assert len(CPSC2019(tmp_path, verbose=0)) == len(RECORDS)
    kept = (tmp_path / "records.json").read_text()
    assert json.loads(kept)["rec"] == RECORDS

    assert len(CPSC2019(tmp_path, subsample=0.5, verbose=0)) < len(RECORDS)
    assert (tmp_path / "records.json").read_text() == kept
