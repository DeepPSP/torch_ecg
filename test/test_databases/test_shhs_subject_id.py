"""
The subject id that `SHHS` attaches to a record, which is made of the name of the record alone.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import pytest

from torch_ecg.databases import SHHS

RECORDS = ["shhs1-200001", "shhs2-200001"]


class _Records:
    """What `get_subject_id` reads of a reader: its records by index, and the way it splits the name of a record."""

    rec_name_pattern = "^shhs[12]\\-\\d{6}$"
    split_rec_name = SHHS.split_rec_name

    def __getitem__(self, index):
        return RECORDS[index]


def test_get_subject_id_counts_the_visit_of_the_record():
    """A subject has one id for each of its visits; the record is given by name or by index, and a name of another form is refused."""
    reader = _Records()
    assert SHHS.get_subject_id(reader, "shhs1-200001") == 300001200001
    assert SHHS.get_subject_id(reader, "shhs2-200001") == 300002200001
    assert [SHHS.get_subject_id(reader, index) for index in range(len(RECORDS))] == [300001200001, 300002200001]
    with pytest.raises(AssertionError, match="Invalid record name"):
        SHHS.get_subject_id(reader, "shhs1-20000")
