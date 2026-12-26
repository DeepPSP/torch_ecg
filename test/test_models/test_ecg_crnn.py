""" """

import itertools
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, List

import pytest
import torch
from torch import nn
from tqdm.auto import tqdm

from torch_ecg.cfg import CFG
from torch_ecg.model_configs import ECG_CRNN_CONFIG
from torch_ecg.model_configs.ati_cnn import ATI_CNN_CONFIG
from torch_ecg.models._nets import AttentivePooling
from torch_ecg.models.ecg_crnn import ECG_CRNN, ECG_CRNN_v1
from torch_ecg.models.registry import ATTN_LAYERS
from torch_ecg.utils.utils_nn import SizeMixin

_TMP_DIR = Path(__file__).parents[1] / "tmp"
_TMP_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
N_LEADS = 12
LEAD_LEN = 2000


def _config_of(attention: str, rnn: str = "none", global_pool: str = "max") -> CFG:
    """The default config with `resnet_18`, no RNN unless told otherwise, and the attention named `attention`."""
    config = deepcopy(ECG_CRNN_CONFIG)
    config.cnn.name = "resnet_18"  # type: ignore
    config.rnn.name = rnn  # type: ignore
    config.attn.name = attention  # type: ignore
    config.global_pool = global_pool  # type: ignore
    return config


class _PassThrough(nn.Module, SizeMixin):
    """An attention of one's own, which gives the features as it takes them, scaled."""

    def __init__(self, in_channels: int, **kwargs: Any) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.settings = dict(kwargs)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * self.settings.get("scale", 1.0)

    def compute_output_shape(self, seq_len=None, batch_size=None):
        return (batch_size, self.in_channels, seq_len)


@pytest.fixture
def own_attention() -> List[str]:
    """Register an attention of one's own under three names, each of which contains the name of a registered attention."""
    names = ["transformer_encoder_mine", "se_mine", "SelfAttentionMine"]
    for name in names:
        ATTN_LAYERS.register(name=name)(_PassThrough)
    yield names
    for name in names:
        del ATTN_LAYERS._module_dict[name]


@torch.no_grad()
def test_ecg_crnn():
    n_leads = 12
    classes = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
    inp = torch.randn(2, n_leads, 2000).to(DEVICE)

    grid = itertools.product(
        [cnn_name for cnn_name in ECG_CRNN_CONFIG.cnn.keys() if cnn_name != "name"],  # type: ignore
        [rnn_name for rnn_name in ECG_CRNN_CONFIG.rnn.keys() if rnn_name != "name"] + ["none"],  # type: ignore
        [attn_name for attn_name in ECG_CRNN_CONFIG.attn.keys() if attn_name != "name"] + ["none"],  # type: ignore
        ["none", "max", "avg"],  # global pool
    )
    total = (len(ECG_CRNN_CONFIG.cnn.keys()) - 1) * len(ECG_CRNN_CONFIG.rnn.keys()) * len(ECG_CRNN_CONFIG.attn.keys()) * 3  # type: ignore

    for cnn_name, rnn_name, attn_name, global_pool in tqdm(grid, total=total, mininterval=1):
        config = deepcopy(ECG_CRNN_CONFIG)
        config.cnn.name = cnn_name  # type: ignore
        config.rnn.name = rnn_name  # type: ignore
        config.attn.name = attn_name  # type: ignore
        config.global_pool = global_pool

        model = ECG_CRNN(classes=classes, n_leads=n_leads, config=config).to(DEVICE)
        model = model.eval()
        out = model(inp)
        assert out.shape == model.compute_output_shape(seq_len=inp.shape[-1], batch_size=inp.shape[0])

        model_v1 = ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config).to(DEVICE)
        model_v1 = model_v1.eval()
        out_v1 = model_v1(inp)
        assert out_v1.shape == model_v1.compute_output_shape(seq_len=inp.shape[-1], batch_size=inp.shape[0])

        # load weights from v1, which gives the same numbers
        model.cnn.load_state_dict(model_v1.cnn.state_dict())
        if model.rnn.__class__.__name__ != "Identity":
            model.rnn.load_state_dict(model_v1.rnn.state_dict())  # type: ignore
        if model.attn.__class__.__name__ != "Identity":
            model.attn.load_state_dict(model_v1.attn.state_dict())  # type: ignore
        model.clf.load_state_dict(model_v1.clf.state_dict())
        torch.testing.assert_close(model(inp), out_v1)

    doi = model.doi  # type: ignore
    assert isinstance(doi, list)
    assert all([isinstance(d, str) for d in doi]), doi
    doi = model_v1.doi  # type: ignore
    assert isinstance(doi, list)
    assert all([isinstance(d, str) for d in doi]), doi


def test_warns_errors():
    n_leads = 12
    classes = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
    inp = torch.randn(2, n_leads, 2000).to(DEVICE)

    with pytest.warns(RuntimeWarning, match="No config is provided, using default config"):
        model = ECG_CRNN(classes=classes, n_leads=n_leads).to(DEVICE)
    with pytest.warns(RuntimeWarning, match="No config is provided, using default config"):
        model_v1 = ECG_CRNN_v1(classes=classes, n_leads=n_leads).to(DEVICE)

    with pytest.raises(NotImplementedError, match="Implement a task-specific inference method."):
        model.inference(inp)

    with pytest.raises(NotImplementedError, match="Implement a task-specific inference method."):
        model_v1.inference(inp)

    config = deepcopy(ECG_CRNN_CONFIG)
    config.cnn.name = "not_implemented"  # type: ignore
    config.cnn.not_implemented = {}  # type: ignore
    with pytest.raises(NotImplementedError, match="CNN \042.+\042 not implemented yet"):
        ECG_CRNN(classes=classes, n_leads=n_leads, config=config)
    with pytest.raises(NotImplementedError, match="CNN \042.+\042 not implemented yet"):
        ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)

    config = deepcopy(ECG_CRNN_CONFIG)
    config.rnn.name = "not_implemented"  # type: ignore
    config.rnn.not_implemented = {}  # type: ignore
    with pytest.raises(NotImplementedError, match="RNN \042.+\042 not implemented yet"):
        ECG_CRNN(classes=classes, n_leads=n_leads, config=config)
    with pytest.raises(NotImplementedError, match="RNN \042.+\042 not implemented yet"):
        ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)

    config = deepcopy(ECG_CRNN_CONFIG)
    config.attn.name = "not_implemented"  # type: ignore
    config.attn.not_implemented = {}  # type: ignore
    with pytest.raises(NotImplementedError, match="Attention \042.+\042 not implemented yet"):
        ECG_CRNN(classes=classes, n_leads=n_leads, config=config)
    with pytest.raises(NotImplementedError, match="Attention \042.+\042 not implemented yet"):
        ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)

    config = deepcopy(ECG_CRNN_CONFIG)
    config.global_pool = "not_implemented"
    with pytest.raises(NotImplementedError, match="Global Pooling \042.+\042 not implemented yet"):
        ECG_CRNN(classes=classes, n_leads=n_leads, config=config)
    with pytest.raises(NotImplementedError, match="Global Pooling \042.+\042 not implemented yet"):
        ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)

    config = deepcopy(ECG_CRNN_CONFIG)
    config.global_pool = "attn"
    with pytest.raises(NotImplementedError, match="Attentive pooling not implemented yet"):
        ECG_CRNN(classes=classes, n_leads=n_leads, config=config)
    with pytest.raises(NotImplementedError, match="Attentive pooling not implemented yet"):
        ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)


def test_from_v1():
    config = deepcopy(ECG_CRNN_CONFIG)
    n_leads = 12
    classes = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
    model_v1 = ECG_CRNN_v1(classes=classes, n_leads=n_leads, config=config)
    model_v1.save(_TMP_DIR / "ecg_crnn_v1.pth", {"classes": classes, "n_leads": n_leads}, use_safetensors=False)  # type: ignore
    model = ECG_CRNN.from_v1(_TMP_DIR / "ecg_crnn_v1.pth")
    del model
    model, _ = ECG_CRNN.from_v1(_TMP_DIR / "ecg_crnn_v1.pth", return_config=True)  # type: ignore
    (_TMP_DIR / "ecg_crnn_v1.pth").unlink()
    del model_v1, model


def test_ati_cnn():
    n_leads = 12
    classes = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
    config = deepcopy(ATI_CNN_CONFIG)
    model = ECG_CRNN(classes=classes, n_leads=n_leads, config=config).to(DEVICE)
    inp = torch.randn(2, n_leads, 2000).to(DEVICE)
    out = model(inp)
    assert out.shape == model.compute_output_shape(inp.shape[-1], inp.shape[0])


@torch.no_grad()
def test_crnn_lstm_without_sequences():
    """With `retseq` False, the classifier receives the final hidden state of each direction of the LSTM."""
    n_leads = 12
    classes = ["NSR", "AF", "PVC", "LBBB", "RBBB", "PAB", "VFL"]
    inp = torch.randn(2, n_leads, 2000).to(DEVICE)
    # the first half of the signal replaced
    other_inp = inp.clone()
    other_inp[..., :1000] = torch.randn(2, n_leads, 1000).to(DEVICE)

    for base_config in [ATI_CNN_CONFIG, ECG_CRNN_CONFIG]:
        for hidden_sizes in [None, [32]]:
            config = deepcopy(base_config)
            config.rnn.name = "lstm"  # type: ignore
            config.rnn.lstm.retseq = False  # type: ignore
            config.rnn.lstm.bidirectional = True  # type: ignore
            config.attn.name = "none"  # type: ignore
            config.global_pool = "none"  # type: ignore
            if hidden_sizes is not None:
                config.rnn.lstm.hidden_sizes = hidden_sizes  # type: ignore
            hidden_size = config.rnn.lstm.hidden_sizes[-1]  # type: ignore

            for model_cls in [ECG_CRNN, ECG_CRNN_v1]:
                model = model_cls(classes=classes, n_leads=n_leads, config=config).to(DEVICE)
                model.eval()
                # (batch_size, channels, seq_len) --> (seq_len, batch_size, channels)
                rnn_input = model.cnn(inp).permute(2, 0, 1)
                rnn_output = model.rnn(rnn_input)  # type: ignore
                features = model.extract_features(inp)
                out = model(inp)
                assert rnn_output.shape == (inp.shape[0], 2 * hidden_size)
                assert features.shape == rnn_output.shape
                assert out.shape == (inp.shape[0], len(classes))
                assert out.shape == model.compute_output_shape(inp.shape[-1], inp.shape[0])
                # the classifier takes the output of the LSTM as it is
                assert torch.equal(out, model.clf(features))  # type: ignore
                clf_in_features = [module for module in model.clf if isinstance(module, torch.nn.Linear)][0].in_features
                assert clf_in_features == rnn_output.shape[-1]

                # the final hidden state of each direction of the last LSTM layer of the model
                sequence, hx = rnn_input, None
                for module in model.rnn:  # type: ignore
                    if isinstance(module, torch.nn.LSTM):
                        sequence, hx = module(sequence)
                    else:
                        sequence = module(sequence)
                h_n = hx[0]
                assert torch.equal(rnn_output, torch.cat([h_n[-2], h_n[-1]], dim=-1))

                # the backward half changes with the start of the signal;
                # with one LSTM layer, the state after the last time step,
                # which it used to be, would not
                other_rnn_output = model.rnn(model.cnn(other_inp).permute(2, 0, 1))  # type: ignore
                assert not torch.allclose(rnn_output[..., hidden_size:], other_rnn_output[..., hidden_size:])


@pytest.mark.parametrize("name", ATTN_LAYERS.list_all())
def test_attention_names(name):
    """Every name an attention is registered under builds that attention, with the settings that the config gives its family."""
    attention_class = ATTN_LAYERS.get(name)
    assert attention_class is not None
    config = _config_of(name)
    inp = torch.randn(2, N_LEADS, LEAD_LEN).to(DEVICE)
    for model_cls in [ECG_CRNN, ECG_CRNN_v1]:
        if attention_class is AttentivePooling:
            # it pools over the time steps, so that the global pooling of the config is not used
            with pytest.warns(RuntimeWarning, match="pools over the time steps"):
                model = model_cls(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                model = model_cls(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
        assert type(model.attn) is attention_class
        out = model(inp)
        assert out.shape == model.compute_output_shape(LEAD_LEN, inp.shape[0])
        assert out.shape[0] == inp.shape[0] and out.shape[-1] == len(CLASSES)
        if attention_class is AttentivePooling:
            assert out.shape == (inp.shape[0], len(CLASSES))


def test_attention_settings_under_another_name():
    """The settings of an attention are read under the name it is given, else under another name of the same attention."""
    config = _config_of("Transformer")
    config.attn.Transformer = deepcopy(config.attn.transformer)
    config.attn.Transformer.hidden_size = 64
    config.attn.Transformer.num_layers = 2
    config.attn.transformer.hidden_size = 128
    model = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config)
    assert model.attn.encoder.layers[0].linear1.out_features == 64
    assert len(model.attn.encoder.layers) == 2
    # no settings under this name: those of the same attention under another name
    config.attn.name = "transformer_encoder"
    del config.attn.Transformer
    model = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config)
    assert model.attn.encoder.layers[0].linear1.out_features == 128
    assert len(model.attn.encoder.layers) == 1


@pytest.mark.parametrize("global_pool", ["none", "max", "avg"])
@pytest.mark.parametrize("rnn", ["none", "lstm"])
def test_attentive_pooling(rnn, global_pool):
    """`attentive_pooling` leaves no time step, and a global pooling of the config is ignored, with a warning."""
    inp = torch.randn(2, N_LEADS, LEAD_LEN).to(DEVICE)
    for model_cls in [ECG_CRNN, ECG_CRNN_v1]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            config = _config_of("attentive_pooling", rnn, global_pool)
            model = model_cls(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
        messages = [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)]
        if global_pool == "none":
            assert messages == []
        else:
            assert messages == [
                f"since the attention `attentive_pooling` pools over the time steps, hence global pooling `{global_pool}` is ignored"
            ]
        with torch.no_grad():
            features = model.extract_features(inp)
            out = model(inp)
        assert features.shape == model.attn.compute_output_shape(None, inp.shape[0])
        assert features.ndim == 2
        assert out.shape == (inp.shape[0], len(CLASSES)) == model.compute_output_shape(LEAD_LEN, inp.shape[0])


def test_attention_of_one_own(own_attention):
    """A name of one's own that contains the name of a registered attention names the attention of one's own."""
    inp = torch.randn(2, N_LEADS, LEAD_LEN).to(DEVICE)
    for name in own_attention:
        config = _config_of(name, global_pool="none")
        config.attn[name] = CFG(scale=0.5)
        model = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
        assert type(model.attn) is _PassThrough
        # it takes and gives the features as (batch_size, channels, seq_len)
        with torch.no_grad():
            features = model.extract_features(inp)
        assert torch.equal(features, model.cnn(inp) * 0.5)
        assert model(inp).shape == model.compute_output_shape(LEAD_LEN, inp.shape[0])
        model_v1 = ECG_CRNN_v1(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
        assert type(model_v1.attn) is _PassThrough
        with torch.no_grad():
            assert torch.equal(model_v1.extract_features(inp), model_v1.cnn(inp) * 0.5)
        assert model_v1(inp).shape == model_v1.compute_output_shape(LEAD_LEN, inp.shape[0])


def test_attention_name_not_registered():
    """A name that names no registered attention raises `NotImplementedError`, which names the nearest one if it is a misspelling."""
    config = _config_of("self_attention_mine")
    config.attn.self_attention_mine = CFG()
    for model_cls in [ECG_CRNN, ECG_CRNN_v1]:
        with pytest.raises(NotImplementedError, match='Attention "self_attention_mine" not implemented yet'):
            model_cls(classes=CLASSES, n_leads=N_LEADS, config=config)
    config = _config_of("self_attenton")
    with pytest.raises(NotImplementedError, match="Did you mean `self_attention`?"):
        ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config)
