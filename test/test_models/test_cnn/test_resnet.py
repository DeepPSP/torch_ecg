""" """

from copy import deepcopy

import torch
from tqdm.auto import tqdm

from torch_ecg.model_configs.cnn.resnet import (  # smaller resnets; vanilla resnet; cpsc2018 resnet; stanford resnet; ResNet Nature Communications; TresNet
    resnet_cpsc2018,
    resnet_cpsc2018_leadwise,
    resnet_nature_comm,
    resnet_nature_comm_bottle_neck,
    resnet_nature_comm_bottle_neck_gc,
    resnet_nature_comm_bottle_neck_nl,
    resnet_nature_comm_bottle_neck_se,
    resnet_nature_comm_gc,
    resnet_nature_comm_nl,
    resnet_nature_comm_se,
    resnet_stanford,
    resnet_vanilla_18,
    resnet_vanilla_34,
    resnet_vanilla_50,
    resnet_vanilla_101,
    resnet_vanilla_152,
    resnet_vanilla_wide_50_2,
    resnet_vanilla_wide_101_2,
    resnetN,
    resnetNB,
    resnetNBS,
    resnetNS,
    resnext_vanilla_50_32x4d,
    resnext_vanilla_101_32x8d,
    tresnetF,
    tresnetL,
    tresnetM,
    tresnetM_V2,
    tresnetN,
    tresnetP,
    tresnetS,
    tresnetXL,
)
from torch_ecg.models.cnn.resnet import ResNet, ResNetBasicBlock

IN_CHANNELS = 12
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def test_resnet():
    inp = torch.randn(2, IN_CHANNELS, 2000).to(DEVICE)

    idx = 0
    for item in tqdm(
        [
            # smaller resnets
            resnetN,
            resnetNB,
            resnetNS,
            resnetNBS,
            # vanilla resnet
            resnet_vanilla_18,
            resnet_vanilla_34,
            resnet_vanilla_50,
            resnet_vanilla_101,
            resnet_vanilla_152,
            resnext_vanilla_50_32x4d,
            resnext_vanilla_101_32x8d,
            resnet_vanilla_wide_50_2,
            resnet_vanilla_wide_101_2,
            # cpsc2018 resnet
            resnet_cpsc2018,
            resnet_cpsc2018_leadwise,
            # stanford resnet
            resnet_stanford,
            # ResNet Nature Communications
            resnet_nature_comm,
            resnet_nature_comm_se,
            resnet_nature_comm_nl,
            resnet_nature_comm_gc,
            resnet_nature_comm_bottle_neck,
            resnet_nature_comm_bottle_neck_se,
            resnet_nature_comm_bottle_neck_gc,
            resnet_nature_comm_bottle_neck_nl,
            # TresNet
            tresnetF,
            tresnetP,
            tresnetN,
            tresnetS,
            tresnetM,
            tresnetL,
            tresnetXL,
            tresnetM_V2,
        ],
        mininterval=1,
        desc="Testing ResNet",
    ):
        config = deepcopy(item)
        if idx == 0:
            config["dropouts"] = {"p": 0.2, "type": None}
        elif idx == 1:
            config["dropouts"] = {"p": 0.2, "type": "1d"}
        model = ResNet(in_channels=IN_CHANNELS, **config).to(DEVICE)
        model = model.eval()
        out = model(inp)
        assert out.shape == model.compute_output_shape(seq_len=inp.shape[-1], batch_size=inp.shape[0])
        assert model.in_channels == IN_CHANNELS
        assert isinstance(model.doi, list)
        idx += 1


@torch.no_grad()
def test_resnet_stanford():
    """`resnet_stanford` keeps the structure it has been built with so far."""
    model = ResNet(in_channels=IN_CHANNELS, **deepcopy(resnet_stanford)).to(DEVICE)
    blocks = [module for module in model.modules() if isinstance(module, ResNetBasicBlock)]
    # 8 building blocks in 4 macro blocks of 2; the filters double at the first block of each macro block
    assert len(blocks) == 8
    assert [block.main_stream.cba_0.conv1d.out_channels for block in blocks] == [
        72 * 2**idx for idx in range(4) for _ in range(2)
    ]
    # every macro block subsamples at its first building block
    assert [block.main_stream.cba_0.conv1d.stride[0] for block in blocks] == [2, 1] * 4
    output_shape = model.compute_output_shape(seq_len=4000, batch_size=2)
    assert list(model(torch.randn(2, IN_CHANNELS, 4000).to(DEVICE)).shape) == list(output_shape)
