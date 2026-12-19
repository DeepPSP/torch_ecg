"""
The challenge score of CPSC2021, read from records written on the fly.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import json
from pathlib import Path

import numpy as np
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
