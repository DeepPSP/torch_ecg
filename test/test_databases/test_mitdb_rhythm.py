"""
The rhythm annotations of MITDB, read from a record written on the fly.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from torch_ecg.cfg import CFG
from torch_ecg.databases import MITDB

FS, SIG_LEN = 360, 3600  # 10 s


@pytest.fixture(scope="module")
def reader(tmp_path_factory: pytest.TempPathFactory) -> MITDB:
    """A database of one record: 5 s of normal rhythm, then 2.5 s of atrial fibrillation, then 2.5 s of ventricular tachycardia."""
    wfdb = pytest.importorskip("wfdb")
    db_dir: Path = tmp_path_factory.mktemp("mitdb")
    wfdb.wrsamp(
        "100",
        fs=FS,
        units=["mV", "mV"],
        sig_name=["MLII", "V5"],
        p_signal=np.zeros((SIG_LEN, 2)),
        fmt=["16", "16"],
        write_dir=str(db_dir),
    )
    # a beat annotation every 0.25 s up to the last sample, so that the last rhythm runs to the end of the record
    samples = np.arange(0, SIG_LEN + 1, FS // 4)
    aux_note = [""] * len(samples)
    for sample, rhythm in zip([0, 5 * FS, int(7.5 * FS)], ["(N", "(AFIB", "(VT"]):
        aux_note[samples.tolist().index(sample)] = rhythm
    wfdb.wrann("100", "atr", sample=samples, symbol=["N"] * len(samples), aux_note=aux_note, write_dir=str(db_dir))
    return MITDB(db_dir, verbose=0)


def _mask_counts(reader: MITDB, rhythm_types) -> dict:
    """The values of the rhythm mask of the whole record, with the number of samples that carry each."""
    mask = reader.load_ann(0, beat_format="dict", rhythm_format="mask", rhythm_types=rhythm_types)["rhythm"]
    assert mask.shape == (SIG_LEN,)
    values, counts = np.unique(mask, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def test_mask_values(reader):
    """A mask numbers the rhythm types in the order of `rhythm_types`, and of `rhythm_types_map` by default."""
    index = reader.rhythm_types_map
    normal, afib, vt = 5 * FS, int(2.5 * FS), int(2.5 * FS)
    assert _mask_counts(reader, None) == {index["N"]: normal, index["AFIB"]: afib, index["VT"]: vt}
    # an unselected rhythm is no boundary: the selected rhythm before it goes on
    assert _mask_counts(reader, ["N", "AFIB"]) == {0: normal, 1: afib + vt}
    assert _mask_counts(reader, ["AFIB", "N"]) == {1: normal, 0: afib + vt}
    assert _mask_counts(reader, ["(N", "(AFIB"]) == {0: normal, 1: afib + vt}
    # a type that does not occur in the record still has its number
    assert _mask_counts(reader, ["N", "VT", "AFIB"]) == {0: normal, 1: vt, 2: afib}


def test_mask_ignores_what_no_selected_rhythm_covers(reader):
    """The samples before the first selected rhythm take one value of their own, which no number of a rhythm type is."""
    index = reader.rhythm_types_map
    counts = _mask_counts(reader, ["VT"])
    ignored = [value for value in counts if value != 0]
    assert len(ignored) == 1
    assert ignored[0] not in index.values()
    assert counts == {ignored[0]: SIG_LEN - int(2.5 * FS), 0: int(2.5 * FS)}


def test_intervals(reader):
    """In the format of intervals, only the selected rhythms are returned, and the indices follow `sampfrom`."""
    ann = reader.load_ann(0, rhythm_types=["AFIB", "VT"])
    assert ann["rhythm"].keys() == {"AFIB", "VT"}
    np.testing.assert_array_equal(ann["rhythm"]["AFIB"], [[5 * FS, int(7.5 * FS)]])
    np.testing.assert_array_equal(ann["rhythm"]["VT"], [[int(7.5 * FS), SIG_LEN]])
    ann = reader.load_ann(0, sampfrom=FS, rhythm_types=["AFIB", "VT"])
    np.testing.assert_array_equal(ann["rhythm"]["AFIB"], [[4 * FS, int(6.5 * FS)]])
    np.testing.assert_array_equal(ann["rhythm"]["VT"], [[int(6.5 * FS), SIG_LEN - FS]])


def test_dataset_binarizes_by_its_own_rhythm_numbers(reader, tmp_path):
    """The dataset tells AFIB from the other rhythms by the numbers of its rhythm classes, which differ from the reader's."""
    from scipy.io import savemat

    from torch_ecg._preprocessors import PreprocManager
    from torch_ecg.databases.datasets import MITDBTrainCfg
    from torch_ecg.databases.datasets.mitdb.mitdb_dataset import _FastDataReader

    config = deepcopy(MITDBTrainCfg)
    numbers = config.rhythm_segmentation.class_map
    assert numbers["AFIB"] != reader.rhythm_types_map["AFIB"]

    def write(path, arrays):
        path.parent.mkdir(parents=True, exist_ok=True)
        savemat(path, arrays)

    # a segment of the `af_event` task: 5 s of AFIB, 5 s of AFL, 5 s of normal rhythm
    config.af_event.input_len = 300
    write(tmp_path / "seg" / "data" / "100" / "seg_100_0.mat", {"ecg": np.zeros((2, 300))})
    write(
        tmp_path / "seg" / "ann" / "100" / "seg_100_0.mat",
        {"rhythm_mask": np.repeat([numbers[k] for k in ["AFIB", "AFL", "N"]], 100)},
    )
    fast_reader = _FastDataReader(
        config=config,
        task="af_event",
        seg_ppm=PreprocManager(),
        file_dirs=CFG(data={"100": tmp_path / "seg" / "data" / "100"}, ann={"100": tmp_path / "seg" / "ann" / "100"}),
        files=["seg_100_0"],
        file_ext="mat",
    )
    _, label, _ = fast_reader[0]
    np.testing.assert_array_equal(label.squeeze(-1), np.repeat([1, 0, 0], 100))

    # an RR sequence of the `rr_lstm` task: 10 beats of each of the three rhythms
    write(
        tmp_path / "rr" / "rr_100_0.mat",
        {"rr": np.full(30, 0.8), "label": np.repeat([numbers[k] for k in ["AFIB", "NOD", "N"]], 10)},
    )
    fast_reader = _FastDataReader(
        config=config,
        task="rr_lstm",
        seg_ppm=PreprocManager(),
        file_dirs={"100": tmp_path / "rr"},
        files=["rr_100_0"],
        file_ext="mat",
    )
    _, label, _ = fast_reader[0]
    np.testing.assert_array_equal(label.squeeze(-1), np.repeat([1, 0, 0], 10))
