"""
The challenge metrics of `CINC2020` and `CINC2021`, on labels and predictions drawn at random:
they need no record, so these tests are not marked ``db`` and run with the rest.
"""

import numpy as np

from torch_ecg.cfg import DEFAULTS
from torch_ecg.databases.aux_data.cinc2020_aux_data import dx_mapping_scored as dx_mapping_scored_2020
from torch_ecg.databases.aux_data.cinc2021_aux_data import dx_mapping_scored as dx_mapping_scored_2021
from torch_ecg.databases.physionet_databases.cinc2020 import compute_all_metrics
from torch_ecg.databases.physionet_databases.cinc2021 import compute_metrics, compute_metrics_detailed


def _labels_and_predictions(classes):
    """The true labels, the probabilities and the binary predictions of 32 records, drawn at random."""
    n_records, n_classes = 32, len(classes)
    truth = DEFAULTS.RNG_randint(0, 1, size=(n_records, n_classes))
    probs = DEFAULTS.RNG.uniform(size=(n_records, n_classes))
    thresholds = DEFAULTS.RNG.uniform(size=(n_classes,))
    return truth, probs, (probs > thresholds).astype(int)


def test_metrics_of_cinc2020():
    classes = dx_mapping_scored_2020.Abbreviation.tolist()
    truth, probs, binary_pred = _labels_and_predictions(classes)
    metrics = compute_all_metrics(classes=classes, truth=truth, binary_pred=binary_pred, scalar_pred=probs)
    assert isinstance(metrics, tuple)
    assert all(isinstance(m, float) for m in metrics), [(m, type(m)) for m in metrics]


def test_metrics_of_cinc2021():
    classes = dx_mapping_scored_2021.Abbreviation.tolist()
    truth, probs, binary_pred = _labels_and_predictions(classes)
    metrics = compute_metrics(classes=classes, truth=truth, binary_pred=binary_pred, scalar_pred=probs)
    assert isinstance(metrics, tuple)
    assert all(isinstance(m, float) for m in metrics), [(m, type(m)) for m in metrics]

    metrics = compute_metrics_detailed(classes=classes, truth=truth, binary_pred=binary_pred, scalar_pred=probs)
    assert isinstance(metrics, tuple)
    assert all(isinstance(m, (float, np.ndarray)) for m in metrics), [(m, type(m)) for m in metrics]
