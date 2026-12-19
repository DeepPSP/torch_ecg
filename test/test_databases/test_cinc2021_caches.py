"""
The stats and the lists of records that `CINC2021` keeps in its folder,
read from copies of the sample records of the repository.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import shutil
from pathlib import Path

import pytest

from torch_ecg.databases import CINC2021

SAMPLE = Path(__file__).absolute().parents[2] / "sample-data" / "cinc2021"
RECORDS = ["E07500", "E07501", "HR06000", "JS20000"]


def _put(folder: Path, records) -> Path:
    """Copy `records` from the sample data into `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    for rec in records:
        for ext in [".hea", ".mat"]:
            shutil.copy(SAMPLE / f"{rec}{ext}", folder / f"{rec}{ext}")
    return folder


def _lists(reader) -> dict:
    """The records listed for each diagnosis that has any."""
    return {d: list(recs) for d, recs in reader.diagnoses_records_list.items() if recs}


def test_stats_and_lists_follow_the_records(tmp_path):
    """The stats and the lists kept in the folder are made again when the records of the folder are no longer the ones they were made for."""
    folder = _put(tmp_path / "cinc2021", RECORDS)
    reader = CINC2021(folder, verbose=0)
    listed = _lists(reader)
    assert len(reader.df_stats) == len(reader) == len(RECORDS)
    assert (folder / "challenge-2021-stats.csv").is_file()
    assert (folder / "challenge-2021-diagnoses_records_list.json").is_file()
    taken_out = "HR06000"
    assert taken_out in sum(listed.values(), [])

    # a reader built again on the folder as it is reads the stats and the list kept there, to the same effect
    again = CINC2021(folder, verbose=0)
    assert _lists(again) == listed
    assert len(again.df_stats) == len(RECORDS)

    # a record taken out of the folder: the stats kept for it count as absent, and the lists are made again
    for ext in [".hea", ".mat"]:
        (folder / f"{taken_out}{ext}").unlink()
    reader = CINC2021(folder, verbose=0)
    with pytest.warns(RuntimeWarning, match="the dataframe of stats is empty"):
        assert reader.df_stats.empty
    listed = _lists(reader)
    assert len(reader.df_stats) == len(reader) == len(RECORDS) - 1
    assert taken_out not in sum(listed.values(), [])

    # a record put back into the folder enters them again
    _put(folder, [taken_out])
    reader = CINC2021(folder, verbose=0)
    with pytest.warns(RuntimeWarning, match="the dataframe of stats is empty"):
        assert reader.df_stats.empty
    listed = _lists(reader)
    assert len(reader.df_stats) == len(reader) == len(RECORDS)
    assert taken_out in sum(listed.values(), [])


def test_a_subsampled_reader_keeps_the_folder_as_it_found_it(tmp_path):
    """The stats and the lists of a reader on a subsample are those of the subsample alone, and stay out of the folder."""
    folder = _put(tmp_path / "cinc2021", RECORDS)
    reader = CINC2021(folder, subsample=0.5, verbose=0)
    _lists(reader)
    assert 0 < len(reader.df_stats) == len(reader) < len(RECORDS)
    assert not (folder / "challenge-2021-stats.csv").exists()
    assert not (folder / "challenge-2021-diagnoses_records_list.json").exists()
