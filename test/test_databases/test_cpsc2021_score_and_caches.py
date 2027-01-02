"""
CPSC2021, read from records written on the fly: the challenge score,
and the stats and the lists of records that the reader keeps in its folder.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from torch_ecg.databases import CPSC2021
from torch_ecg.databases.cpsc_databases.cpsc2021 import RefInfo, compute_challenge_metric, score, ue_calculate

FS, SIG_LEN, RR = 200, 2000, 40  # 10 s, one beat every 0.2 s
EXTS = [".hea", ".dat", ".atr"]
COMMENT = {"N": "non atrial fibrillation", "AFp": "paroxysmal atrial fibrillation", "AFf": "persistent atrial fibrillation"}


def _write_record(db_dir: Path, rec: str, label: str, notes: dict = {}) -> str:
    """Write a record of `SIG_LEN` samples with an R peak every `RR` samples and the rhythm annotation `notes` on its sample; the scorer pairs each "(AFIB" with the one "(N" after it. A sample of `SIG_LEN` is written as it is, one past the last sample."""
    wfdb = pytest.importorskip("wfdb")
    db_dir.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        rec,
        fs=FS,
        units=["mV"],
        sig_name=["I"],
        p_signal=np.zeros((SIG_LEN, 1)),
        fmt=["16"],
        comments=[COMMENT[label]],
        write_dir=str(db_dir),
    )
    samples = sorted(set(range(0, SIG_LEN, RR)) | set(notes))
    wfdb.wrann(
        rec,
        "atr",
        sample=np.array(samples),
        symbol=["N"] * len(samples),
        aux_note=[notes.get(sample, "") for sample in samples],
        write_dir=str(db_dir),
    )
    return str(db_dir / rec)


def _answer(folder: Path, rec: str, endpoints: list) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{rec}.json").write_text(json.dumps({"predict_endpoints": [[int(start), int(end)] for start, end in endpoints]}))
    return folder


def test_ue_calculate_reads_an_endpoint_outside_the_record_at_its_edge():
    """The reference annotations end an episode that lasts to the end of the record at `len_sig`, one past the last index of the scoring ranges; the official code raises `IndexError` for it."""
    onset, offset = np.zeros(100), np.zeros(100)
    onset[10:20], onset[5:10], offset[80:], offset[75:80] = 1, 0.5, 1, 0.5
    true = [[12, 85]]
    # inside the record, the score is the one of the official code: two episodes predicted for one true episode halve the sum
    assert ue_calculate([[12, 85], [40, 90]], true, onset, offset) == (1 + 1 + 0 + 1) * 0.5
    # an endpoint at `len_sig`, or past it, is read at the last sample
    assert ue_calculate([[12, 100]], true, onset, offset) == 2
    assert ue_calculate([[12, 150]], true, onset, offset) == 2
    # an endpoint before the first sample is read at the first sample
    assert ue_calculate([[-5, 85]], true, onset, offset) == 1
    assert ue_calculate([], true, onset, offset) == 0


def test_score_of_a_persistent_af_that_ends_at_the_end_of_the_record(tmp_path):
    """One episode that covers the record makes it a persistent AF, whether its end is `len_sig - 1` or `len_sig`."""
    data = tmp_path / "data"
    rec = "data_3_1"
    _write_record(data, rec, "AFf", {0: "(AFIB", SIG_LEN - RR: "(N"})
    # the class of the record, and the onset and the offset of its single episode, all right
    for end in [SIG_LEN - 1, SIG_LEN]:
        assert score(str(data), str(_answer(tmp_path / "ans", rec, [[0, end]]))) == 1 + 1 + 1


def test_reference_of_a_record_whose_header_names_no_class(tmp_path):
    """The reference of such a record says what is wrong; the official code prints a message and returns -1, which fails one line later."""
    data = tmp_path / "data"
    path = _write_record(data, "data_1_1", "N")
    header = data / "data_1_1.hea"
    header.write_text(header.read_text().replace(COMMENT["N"], "a rhythm that is no class of the challenge"))
    with pytest.raises(ValueError, match="names none of the classes of the challenge"):
        RefInfo(path)


def test_score_of_a_paroxysmal_af_that_lasts_to_the_end_of_the_record(tmp_path):
    """A prediction that ends the last episode at `len_sig`, as the reference annotation does, gets the full score."""
    data = tmp_path / "data"
    rec = "data_2_1"
    path = _write_record(data, rec, "AFp", {5 * FS: "(AFIB", SIG_LEN: "(N"})
    ref = RefInfo(path)
    # the reference gives an episode by the indices of its two annotations, the reader by their samples
    assert ref.endpoints_true.tolist() == [[25, 50]]

    # the official ranges and the ones of the reader agree on this record as on the others
    reader = CPSC2021(data, verbose=0)
    # the plot of the record: one axis for its one lead, with one span per R peak of the record
    plt = pytest.importorskip("matplotlib.pyplot")
    reader.plot(rec, leads=[0], ticks_granularity=0)
    assert len(plt.gcf().axes) == 1
    assert len(plt.gcf().axes[0].patches) == SIG_LEN // RR
    plt.close("all")
    onset, offset = reader.gen_endpoint_score_mask(rec, verbose=0)
    np.testing.assert_allclose(onset, ref.onset_score_range)
    np.testing.assert_allclose(offset, ref.offset_score_range)
    # the reader keeps the end of the episode at `len_sig`, and leaves the annotation there out of its R peaks
    episodes = reader.load_ann(rec, field="af_episodes")
    assert episodes == [[5 * FS, SIG_LEN]]
    assert len(reader.load_ann(rec, field="rpeaks", valid_only=False)) == len(ref.beat_loc) - 1

    for pred in [episodes, [[5 * FS, SIG_LEN - 1]]]:
        assert compute_challenge_metric(2, 2, episodes, pred, onset, offset) == 1 + 1 + 1
    assert score(str(data), str(_answer(tmp_path / "ans", rec, episodes))) == 1 + 1 + 1


@pytest.fixture()
def db_dir(tmp_path) -> Path:
    """A folder of four records: two normal ones, whose numbers make the alphabetical order differ from the order of the stats."""
    db_dir = tmp_path / "cpsc2021"
    for rec, label in [("data_101_1", "N"), ("data_2_2", "N"), ("data_2_1", "AFp"), ("data_3_1", "AFf")]:
        _write_record(db_dir, rec, label)
    return db_dir


def test_stats_and_lists_follow_the_records(db_dir):
    """The stats and the lists that the reader keeps in its folder are made again when the records of the folder are no longer the ones they were made for."""
    reader = CPSC2021(db_dir, verbose=0)
    assert (db_dir / "stats.csv").is_file() and (db_dir / "diagnoses_records_list.json").is_file()
    assert len(reader.df_stats) == len(reader.all_records) == 4

    # a record taken out of the folder leaves the stats and the lists
    for ext in EXTS:
        (db_dir / f"data_2_2{ext}").unlink()
    reader = CPSC2021(db_dir, verbose=0)
    assert len(reader.df_stats) == len(reader.all_records) == 3
    assert reader.diagnoses_records_list["N"] == ["data_101_1"]

    # a record put into the folder enters them
    _write_record(db_dir, "data_5_1", "N")
    reader = CPSC2021(db_dir, verbose=0)
    assert len(reader.df_stats) == len(reader.all_records) == 4
    assert reader.df_stats.set_index("record").at["data_5_1", "sig_len"] == SIG_LEN
    assert reader.diagnoses_records_list["N"] == ["data_5_1", "data_101_1"]


def test_lists_have_one_order_whatever_built_them(db_dir):
    """A list of records read from the folder, and one built with no stats behind it, are the same: in the order of the stats, by subject and by record."""
    reader = CPSC2021(db_dir, verbose=0)
    listed = {label: list(recs) for label, recs in reader.diagnoses_records_list.items()}
    assert listed == {"N": ["data_2_2", "data_101_1"], "AFp": ["data_2_1"], "AFf": ["data_3_1"]}

    # a reader built again on the folder as it is reads the list kept there, to the same effect
    again = CPSC2021(db_dir, verbose=0)
    assert {label: list(recs) for label, recs in again.diagnoses_records_list.items()} == listed

    (db_dir / "diagnoses_records_list.json").unlink()
    reader._stats = pd.DataFrame()
    reader._ls_diagnoses_records()
    assert {label: list(recs) for label, recs in reader.diagnoses_records_list.items()} == listed
    assert not reader.df_stats.empty


def test_header_comments_with_surrounding_whitespace(tmp_path, monkeypatch):
    """Header comments with leading/trailing spaces (as wfdb >= 7.0.0 returns
    for `# comment` lines) are stripped by CPSC2021 and RefInfo."""
    wfdb = pytest.importorskip("wfdb")
    data = tmp_path / "data"
    rec = "data_4_1"
    path = _write_record(data, rec, "AFp", {5 * FS: "(AFIB", SIG_LEN: "(N"})
    hea = data / f"{rec}.hea"
    hea.write_text(hea.read_text().replace(f"#{COMMENT['AFp']}", f"# {COMMENT['AFp']} "))

    reader = CPSC2021(data, verbose=0)
    assert reader.load_label(rec, fmt="a") == "AFp"
    assert reader.load_label(rec, fmt="n") == 2
    assert reader.load_label(rec, fmt="f") == "paroxysmal atrial fibrillation"
    assert reader.load_af_episodes(rec) == [[5 * FS, SIG_LEN]]
    assert reader.diagnoses_records_list["AFp"] == [rec]
    assert RefInfo(path).class_true == 2

    # also verify behavior when wfdb returns padded comments directly
    # (exercises the wfdb >= 7.0.0 path even when running under wfdb < 7)
    real_rdheader = wfdb.rdheader
    real_rdsamp = wfdb.rdsamp

    def padded_rdheader(*args, **kwargs):
        hdr = real_rdheader(*args, **kwargs)
        hdr.comments = [f" {c} " for c in hdr.comments]
        return hdr

    def padded_rdsamp(*args, **kwargs):
        sig, fields = real_rdsamp(*args, **kwargs)
        fields = dict(fields)
        fields["comments"] = [f" {c} " for c in fields["comments"]]
        return sig, fields

    monkeypatch.setattr(wfdb, "rdheader", padded_rdheader)
    monkeypatch.setattr(wfdb, "rdsamp", padded_rdsamp)

    assert reader.load_label(rec, fmt="a") == "AFp"
    assert reader.load_label(rec, fmt="n") == 2
    assert reader.load_label(rec, fmt="f") == "paroxysmal atrial fibrillation"
    assert reader.load_af_episodes(rec) == [[5 * FS, SIG_LEN]]
    assert RefInfo(path).class_true == 2
