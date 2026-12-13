""" """

import itertools
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tqdm.auto import tqdm

from torch_ecg.model_configs.ecg_seq_lab_net import ECG_SEQ_LAB_NET_CONFIG
from torch_ecg.models.ecg_seq_lab_net import ECG_SEQ_LAB_NET, ECG_SEQ_LAB_NET_v1
from torch_ecg.utils.utils_nn import adjust_cnn_filter_lengths

_TMP_DIR = Path(__file__).parents[1] / "tmp"
_TMP_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def test_ecg_seq_lab_net():
    inp = torch.randn(2, 12, 2000).to(DEVICE)
    fs = 400
    classes = ["N"]

    grid = itertools.product(
        ["multi_scopic", "multi_scopic_leadwise"],  # cnn
        ["none", "lstm"],  # rnn
        ["none", "se", "gc", "nl"],  # attn
        [True, False],  # recover_length
    )
    total = 2 * 2 * 4 * 2

    for cnn, rnn, attn, recover_length in tqdm(grid, total=total, mininterval=1):
        config = adjust_cnn_filter_lengths(ECG_SEQ_LAB_NET_CONFIG, fs)
        config.cnn.name = cnn  # type: ignore
        config.rnn.name = rnn  # type: ignore
        config.attn.name = attn  # type: ignore
        config.recover_length = recover_length  # type: ignore

        model = ECG_SEQ_LAB_NET(classes=classes, n_leads=12, config=config).to(DEVICE)  # type: ignore
        model = model.eval()
        out = model(inp)
        assert out.shape == model.compute_output_shape(seq_len=inp.shape[-1], batch_size=inp.shape[0])
        if recover_length:
            assert out.shape[1] == inp.shape[-1]

        model_v1 = ECG_SEQ_LAB_NET_v1(classes=classes, n_leads=12, config=config).to(DEVICE)  # type: ignore
        model_v1 = model_v1.eval()
        out_v1 = model_v1(inp)
        model.cnn.load_state_dict(model_v1.cnn.state_dict())
        if model.rnn.__class__.__name__ != "Identity":
            model.rnn.load_state_dict(model_v1.rnn.state_dict())  # type: ignore
        if model.attn.__class__.__name__ != "Identity":
            model.attn.load_state_dict(model_v1.attn.state_dict())  # type: ignore
        model.clf.load_state_dict(model_v1.clf.state_dict())

    doi = model.doi  # type: ignore
    assert isinstance(doi, list)
    assert all([isinstance(d, str) for d in doi]), doi
    doi = model_v1.doi  # type: ignore
    assert isinstance(doi, list)
    assert all([isinstance(d, str) for d in doi]), doi

    # `http_get` does not overwrite an existing file, so a download left behind by
    # an earlier run would raise FileExistsError before the checkpoint is read
    (_TMP_DIR / "best_model.pth").unlink(missing_ok=True)
    with pytest.raises(RuntimeError, match="Failed to load the checkpoint"):
        ECG_SEQ_LAB_NET.from_remote(
            # a 2021 legacy checkpoint (saved under torch/numpy 1), hosted on
            # Google Drive originally; re-hosted as a release asset because
            # gdrive quota errors made this test flaky (gdown failures
            # escape as-is instead of the expected RuntimeError)
            url="https://github.com/DeepPSP/torch_ecg/releases/download/test-assets-v1/legacy-ecg-seq-lab-net-cpsc2019-v2.pth",
            model_dir=_TMP_DIR,
            filename="best_model.pth",
            weights_only="auto",
        )


def test_warns_errors():
    inp = torch.randn(2, 12, 2000)
    fs = 400
    classes = ["N"]

    with pytest.warns(RuntimeWarning, match="No config is provided, using default config"):
        model = ECG_SEQ_LAB_NET(classes=classes, n_leads=12).to(DEVICE)
    with pytest.warns(RuntimeWarning, match="No config is provided, using default config"):
        model_v1 = ECG_SEQ_LAB_NET_v1(classes=classes, n_leads=12).to(DEVICE)

    with pytest.raises(NotImplementedError, match="Implement a task-specific inference method."):
        model.inference(inp)
    with pytest.raises(NotImplementedError, match="Implement a task-specific inference method."):
        model_v1.inference(inp)


def test_from_v1():
    config = deepcopy(ECG_SEQ_LAB_NET_CONFIG)
    n_leads = 12
    classes = ["N"]
    model_v1 = ECG_SEQ_LAB_NET_v1(classes=classes, n_leads=n_leads, config=config)
    model_v1.save(_TMP_DIR / "ecg_seq_lab_net_v1.pth", {"classes": classes, "n_leads": n_leads}, use_safetensors=False)  # type: ignore
    model = ECG_SEQ_LAB_NET.from_v1(_TMP_DIR / "ecg_seq_lab_net_v1.pth")  # type: ignore
    del model
    model, _ = ECG_SEQ_LAB_NET.from_v1(_TMP_DIR / "ecg_seq_lab_net_v1.pth", return_config=True)  # type: ignore
    (_TMP_DIR / "ecg_seq_lab_net_v1.pth").unlink()
    del model_v1, model
