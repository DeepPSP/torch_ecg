""" """

import inspect

import pytest
import torch

from torch_ecg.models.loss import (
    AsymmetricLoss,
    BCEWithLogitsWithClassWeightLoss,
    FocalLoss,
    MaskedBCEWithLogitsLoss,
    WeightedBCELoss,
    setup_criterion,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


inp = torch.tensor([[10.0, -10.0], [-10.0, 10.0], [-10.0, 10.0]]).to(DEVICE)
targ_1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]).to(DEVICE)
targ_0 = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]).to(DEVICE)
targ_mixed = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]).to(DEVICE)
targ_1_soft = torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9]]).to(DEVICE)
targ_0_soft = torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.9, 0.1]]).to(DEVICE)
targ_mixed_soft = torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]]).to(DEVICE)

class_weight = torch.tensor([1.0, 2.0]).to(DEVICE)


def test_wbce():
    """ """
    criterion_wbce = WeightedBCELoss(torch.ones((1, 2)), PosWeightIsDynamic=True).to(DEVICE)
    assert criterion_wbce(torch.sigmoid(inp), targ_1).item() == pytest.approx(0.0, abs=1e-4)
    assert criterion_wbce(torch.sigmoid(inp), targ_0).item() > 1.0
    assert criterion_wbce(torch.sigmoid(inp), targ_mixed).item() > 1.0 / 3
    assert criterion_wbce(torch.sigmoid(inp), targ_1_soft).item() > criterion_wbce(torch.sigmoid(inp), targ_1).item()
    assert criterion_wbce(torch.sigmoid(inp), targ_0_soft).item() < criterion_wbce(torch.sigmoid(inp), targ_0).item()
    assert (
        criterion_wbce(torch.sigmoid(inp), targ_1).item()
        < criterion_wbce(torch.sigmoid(inp), targ_mixed_soft).item()
        < criterion_wbce(torch.sigmoid(inp), targ_0).item()
    )
    assert (
        criterion_wbce(torch.sigmoid(inp), targ_1_soft).item()
        < criterion_wbce(torch.sigmoid(inp), targ_mixed_soft).item()
        < criterion_wbce(torch.sigmoid(inp), targ_0_soft).item()
    )

    criterion_wbce = WeightedBCELoss(torch.ones((1, 2)), reduce=False).to(DEVICE)
    criterion_wbce(torch.sigmoid(inp), targ_1)
    criterion_wbce = WeightedBCELoss(torch.ones((1, 2)), size_average=False).to(DEVICE)
    criterion_wbce(torch.sigmoid(inp), targ_1)

    with pytest.raises(ValueError, match="Target size \\(.+\\) must be the same as input size \\(.+\\)"):
        criterion_wbce = WeightedBCELoss(torch.ones((1, 2))).to(DEVICE)
        criterion_wbce(torch.sigmoid(inp), targ_1[:, 0:1])


def test_bce_cw():
    """ """
    criterion_bce_cw = BCEWithLogitsWithClassWeightLoss(class_weight=class_weight).to(DEVICE)
    for targ in [targ_1, targ_0, targ_1_soft, targ_0_soft]:
        loss_1 = criterion_bce_cw(inp, targ)
        loss_2 = -class_weight * (targ * torch.log(torch.sigmoid(inp)) + (1 - targ) * torch.log(1 - torch.sigmoid(inp)))
        loss_2 = loss_2.mean()
        assert torch.allclose(loss_1, loss_2, atol=1e-3)


def test_focal():
    """ """
    criterion_focal = FocalLoss(class_weight=class_weight, multi_label=True).to(DEVICE)
    assert criterion_focal(inp, targ_1).item() == pytest.approx(0.0, abs=1e-6)
    assert criterion_focal(inp, targ_0).item() > 1.0
    assert criterion_focal(inp, targ_mixed).item() > 1.0 / 3
    assert criterion_focal(inp, targ_1_soft).item() > criterion_focal(inp, targ_1).item()
    assert criterion_focal(inp, targ_0_soft).item() < criterion_focal(inp, targ_0).item()
    assert (
        criterion_focal(inp, targ_1).item() < criterion_focal(inp, targ_mixed_soft).item() < criterion_focal(inp, targ_0).item()
    )
    assert (
        criterion_focal(inp, targ_1_soft).item()
        < criterion_focal(inp, targ_mixed_soft).item()
        < criterion_focal(inp, targ_0_soft).item()
    )
    assert torch.allclose(criterion_focal.alpha, class_weight, atol=1e-3)

    criterion_focal = FocalLoss(class_weight=class_weight.unsqueeze(0), multi_label=False, reduction="sum").to(DEVICE)
    criterion_focal(inp, targ_1)


def test_asl():
    """ """
    criterion_asl = AsymmetricLoss().to(DEVICE)
    assert criterion_asl(inp, targ_1).item() == pytest.approx(0.0, abs=1e-6)
    assert criterion_asl(inp, targ_0).item() > 1.0
    assert criterion_asl(inp, targ_mixed).item() > 1.0 / 3
    assert criterion_asl(inp, targ_1_soft).item() > criterion_asl(inp, targ_1).item()
    assert criterion_asl(inp, targ_0_soft).item() < criterion_asl(inp, targ_0).item()
    assert criterion_asl(inp, targ_1).item() < criterion_asl(inp, targ_mixed_soft).item() < criterion_asl(inp, targ_0).item()
    assert (
        criterion_asl(inp, targ_1_soft).item()
        < criterion_asl(inp, targ_mixed_soft).item()
        < criterion_asl(inp, targ_0_soft).item()
    )

    criterion_asl = AsymmetricLoss(implementation="deep-psp").to(DEVICE)
    assert criterion_asl(inp, targ_1).item() == pytest.approx(0.0, abs=1e-6)
    assert criterion_asl(inp, targ_0).item() > 1.0
    assert criterion_asl(inp, targ_mixed).item() > 1.0 / 3
    assert criterion_asl(inp, targ_1_soft).item() > criterion_asl(inp, targ_1).item()
    assert criterion_asl(inp, targ_0_soft).item() < criterion_asl(inp, targ_0).item()
    assert criterion_asl(inp, targ_1).item() < criterion_asl(inp, targ_mixed_soft).item() < criterion_asl(inp, targ_0).item()
    assert (
        criterion_asl(inp, targ_1_soft).item()
        < criterion_asl(inp, targ_mixed_soft).item()
        < criterion_asl(inp, targ_0_soft).item()
    )

    criterion_asl = AsymmetricLoss(disable_torch_grad_focal_loss=True, reduction="sum").to(DEVICE)
    criterion_asl(inp, targ_1)

    criterion_asl = AsymmetricLoss(disable_torch_grad_focal_loss=True, reduction="none").to(DEVICE)
    criterion_asl(inp, targ_1)

    with pytest.raises(ValueError, match="`prob_margin` must be non-negative"):
        AsymmetricLoss(prob_margin=-0.1)


@pytest.mark.parametrize("prob_margin", [0.0, 0.05])
@pytest.mark.parametrize("disable_grad", [False, True])
def test_asl_deep_psp_matches_alibaba_miil(prob_margin, disable_grad):
    """deep-psp ASL must match alibaba-miil (Ridnik et al. 2021) in value and grad."""
    logits = torch.tensor([[0.0, 0.5, -1.0, 2.0]], device=DEVICE)
    targets = torch.tensor([[1.0, 0.0, 0.0, 1.0]], device=DEVICE)

    x_miil = logits.clone().requires_grad_(True)
    x_psp = logits.clone().requires_grad_(True)

    loss_miil = AsymmetricLoss(
        gamma_neg=4,
        gamma_pos=1,
        prob_margin=prob_margin,
        disable_torch_grad_focal_loss=disable_grad,
        implementation="alibaba-miil",
    ).to(DEVICE)(x_miil, targets)
    loss_psp = AsymmetricLoss(
        gamma_neg=4,
        gamma_pos=1,
        prob_margin=prob_margin,
        disable_torch_grad_focal_loss=disable_grad,
        implementation="deep-psp",
    ).to(DEVICE)(x_psp, targets)

    assert torch.allclose(loss_psp, loss_miil, atol=1e-6)
    loss_miil.backward()
    loss_psp.backward()
    assert torch.allclose(x_psp.grad, x_miil.grad, atol=1e-6)


def test_asl_deep_psp_fractional_gamma_margin_clipped_grad():
    """Fractional gamma_neg with p <= prob_margin must keep gradients finite."""
    logits = torch.tensor([[-5.0, 0.5, -1.0, 2.0]], device=DEVICE, requires_grad=True)
    targets = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=DEVICE)
    criterion = AsymmetricLoss(
        gamma_neg=0.2,
        gamma_pos=0,
        prob_margin=0.05,
        implementation="deep-psp",
    ).to(DEVICE)
    loss = criterion(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0].item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("implementation", ["alibaba-miil", "deep-psp"])
@pytest.mark.parametrize("disable_grad", [False, True])
@pytest.mark.parametrize("gamma_pos", [1, 0.5])
@pytest.mark.parametrize("gamma_neg", [4, 0.5])
def test_asl_gradients_are_finite_for_vanishing_terms(implementation, disable_grad, gamma_pos, gamma_neg, dtype):
    """A negative label with p <= prob_margin and a positive label with p == 1 do not
    contribute to the loss, whatever the exponents: their gradients are 0, and used to be
    NaN for an exponent below 1 when the focal weight is differentiated.  float16 is
    included, where ``eps`` is not representable."""
    # p = 0.0067, 1.0 (the sigmoid saturates), and 0.62
    logits = torch.tensor([[-5.0, 100.0, 0.5]], device=DEVICE, dtype=dtype, requires_grad=True)
    targets = torch.tensor([[0.0, 1.0, 0.0]], device=DEVICE, dtype=dtype)
    criterion = AsymmetricLoss(
        gamma_neg=gamma_neg,
        gamma_pos=gamma_pos,
        disable_torch_grad_focal_loss=disable_grad,
        implementation=implementation,
    ).to(DEVICE)
    loss = criterion(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, :2].eq(0).all()
    assert logits.grad[0, 2] > 0


def test_mbce():
    criterion_mbce = MaskedBCEWithLogitsLoss().to(DEVICE)
    weight_mask = torch.ones_like(inp).to(DEVICE)
    weight_mask[:, 0] = 10.0
    assert criterion_mbce(inp, targ_1, weight_mask).item() == pytest.approx(0.0, abs=1e-3)
    assert criterion_mbce(inp, targ_0, weight_mask).item() > 10.0 / 3
    assert criterion_mbce(inp, targ_mixed, weight_mask).item() > 10.0 / 3
    assert criterion_mbce(inp, targ_1_soft, weight_mask).item() > criterion_mbce(inp, targ_1, weight_mask).item()
    assert criterion_mbce(inp, targ_0_soft, weight_mask).item() < criterion_mbce(inp, targ_0, weight_mask).item()
    assert (
        criterion_mbce(inp, targ_1, weight_mask).item()
        < criterion_mbce(inp, targ_mixed_soft, weight_mask).item()
        < criterion_mbce(inp, targ_0, weight_mask).item()
    )


def test_setup_criterion():
    criterion = setup_criterion("WeightedBCELoss", pos_weight=torch.ones((1, 2)))
    criterion = setup_criterion("BCEWithLogitsWithClassWeightLoss", class_weight=class_weight)
    criterion = setup_criterion("FocalLoss", class_weight=class_weight)
    criterion = setup_criterion("AsymmetricLoss")
    criterion = setup_criterion("MaskedBCEWithLogitsLoss")

    # the `nn.`-prefixed path (used to go through `eval`)
    criterion = setup_criterion("nn.BCEWithLogitsLoss")
    assert isinstance(criterion, torch.nn.BCEWithLogitsLoss)
    with pytest.raises(AttributeError):
        setup_criterion("nn.NotALoss")

    for name in torch.nn.modules.loss.__all__:
        # skip losses whose constructors have required arguments, e.g.
        # `torch.nn.LinearCrossEntropyLoss` (added in newer versions of
        # torch) requires `in_features` and `num_classes`
        required_params = [
            p
            for p in inspect.signature(getattr(torch.nn, name).__init__).parameters.values()
            if p.name != "self"
            and p.default is inspect.Parameter.empty
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if required_params:
            continue
        criterion = setup_criterion(name)
