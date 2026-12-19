"""
`CINC2018`, read from a record written on the fly: its annotations and their plot.

No file is downloaded, so these tests are not marked ``db`` and run with the rest.
"""

import numpy as np
import pytest

from torch_ecg.databases import CINC2018

FS, SIG_LEN = 200, 200 * 60 * 4  # 4 min
REC = "tr00-0001"
# 1 min awake, 1 min in N1 and 2 min in N2; a snoring arousal of 3 s in the N1, an apnea of 10 s in the N2
STAGES = [(0, "W"), (60 * FS, "N1"), (120 * FS, "N2")]
AROUSALS = [(90 * FS, "arousal_snore", 93 * FS), (150 * FS, "resp_obstructiveapnea", 160 * FS)]


@pytest.fixture(scope="module")
def reader(tmp_path_factory) -> CINC2018:
    """A database of one record: a flat signal, and its annotation file."""
    wfdb = pytest.importorskip("wfdb")
    db_dir = tmp_path_factory.mktemp("cinc2018")
    wfdb.wrsamp(REC, fs=FS, units=["uV"], sig_name=["EEG"], p_signal=np.zeros((SIG_LEN, 1)), fmt=["16"], write_dir=str(db_dir))
    # the reader lists the records by their `.mat` file, which nothing reads here
    (db_dir / f"{REC}.mat").touch()
    # as in the reference files, a sleep stage is named as it is, and an arousal opens with "(" and closes with ")"
    notes = (
        STAGES + [(start, "(" + kind) for start, kind, end in AROUSALS] + [(end, kind + ")") for start, kind, end in AROUSALS]
    )
    notes.sort()
    wfdb.wrann(
        REC,
        "arousal",
        sample=np.array([sample for sample, note in notes]),
        symbol=["N"] * len(notes),
        aux_note=[note for sample, note in notes],
        write_dir=str(db_dir),
    )
    return CINC2018(db_dir, verbose=0)


def test_load_ann(reader):
    """The sleep stages run from one of their annotations to the next, the last one to the end of the record."""
    ann = reader.load_ann(REC)
    assert {stage: np.asarray(intervals).tolist() for stage, intervals in ann["sleep_stages"].items()} == {
        "W": [[0, 60 * FS]],
        "N1": [[60 * FS, 120 * FS]],
        "N2": [[120 * FS, SIG_LEN]],
    }
    assert {kind: np.asarray(intervals).tolist() for kind, intervals in ann["arousals"].items()} == {
        "arousal_snore": [[90 * FS, 93 * FS]],
        "resp_obstructiveapnea": [[150 * FS, 160 * FS]],
    }


def test_plot_ann(reader):
    """Each arousal is a band across the hypnogram, from its start to its end, in epochs of the given length; one colour per type, named in the legend."""
    fig, ax = reader.plot_ann(REC)
    bands = sorted(ax.patches, key=lambda band: band.get_x())
    np.testing.assert_allclose([band.get_x() for band in bands], [start / FS / 30 for start, kind, end in AROUSALS])
    np.testing.assert_allclose([band.get_width() for band in bands], [(end - start) / FS / 30 for start, kind, end in AROUSALS])
    # one colour per type of arousal, named in the legend
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert sorted(labels) == sorted(kind for start, kind, end in AROUSALS)

    # the hypnogram counts epochs of `granularity` seconds, and the bands follow
    fig, ax = reader.plot_ann(REC, granularity=20)
    np.testing.assert_allclose(sorted(band.get_x() for band in ax.patches), [start / FS / 20 for start, kind, end in AROUSALS])
