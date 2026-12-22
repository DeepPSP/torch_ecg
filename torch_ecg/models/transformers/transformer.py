""" """

import warnings
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from ...utils.utils_nn import SizeMixin
from ..registry import ATTN_LAYERS

__all__ = [
    "Transformer",
]


@ATTN_LAYERS.register(name="transformer")
@ATTN_LAYERS.register(name="transformer_encoder")
@ATTN_LAYERS.register()
class Transformer(nn.Module, SizeMixin):
    """Transformer encoder over the time steps of a feature sequence.

    The layer is registered in ``ATTN_LAYERS`` as an attention of
    :class:`~torch_ecg.models.ECG_CRNN`: it takes the features that the CNN,
    and the RNN if there is one, give, one token per time step. It is no
    backbone, as it takes no raw signal; and it adds no positional
    information, so the order of the time steps reaches it only as the CNN,
    or the RNN, encoded it.

    Parameters
    ----------
    input_size : int
        Number of input channels, the width of a token.
    hidden_size : int
        Width of the feed-forward layer of each encoding layer. The usual
        choice is four times `input_size`.
    num_heads : int, default 8
        Number of attention heads. It divides `input_size`, or `input_size`
        is rounded down to a multiple of it by a linear projection, with a
        warning. It is from 1 to `input_size`.

        .. versionchanged:: 0.0.34

            A number out of this range raises ``ValueError``; a number
            greater than `input_size` used to round the width down to 0,
            with an error that did not say why.

    num_layers : int, default 1
        Number of encoding layers. They start from the same random weights,
        as :class:`~torch.nn.TransformerEncoder` copies one layer.
    dropout : float, default 0.1
        Dropout probability.
    batch_first : bool, default True
        If True, the input is of shape ``(batch_size, seq_len, input_size)``,
        otherwise ``(seq_len, batch_size, input_size)``.
    norm_first : bool, default False
        Where the layer normalization stands: after each residual addition
        (post-LN) if ``False``, before the attention and the feed-forward
        layer (pre-LN), with a final layer normalization, if ``True``.
        Post-LN needs a learning rate warm-up to train steadily, pre-LN
        trains without one.

        .. versionadded:: 0.0.34

    **kwargs : dict, optional
        Other hyper-parameters. Only `activation` is read, the activation
        of the feed-forward layer; any other key raises ``RuntimeWarning``.

        .. versionchanged:: 0.0.34

            A key that is not read raises ``RuntimeWarning``; it used to be
            passed over in silence, as ``norm_first`` was.

    """

    __name__ = "Transformer"

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
        batch_first: bool = True,
        norm_first: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError(f"`num_heads` must be at least 1, but got {num_heads}.")
        if num_heads > input_size:
            raise ValueError(
                f"`num_heads` ({num_heads}) is greater than `input_size` ({input_size}), "
                "so that a head would have less than one channel. "
                "Give a `num_heads` that is not greater than `input_size`."
            )
        self.__input_size = input_size
        self.__hidden_size = hidden_size
        self.__num_layers = num_layers
        self.__num_heads = num_heads
        self.__norm_first = norm_first
        self.__batch_first = batch_first

        if self.__input_size % self.__num_heads != 0:
            input_size = self.__input_size
            self.__input_size = self.__input_size // self.__num_heads * self.__num_heads
            warnings.warn(
                f"`input_size` {input_size} is not divisible by `num_heads` {self.__num_heads}, "
                f"so a linear projection first brings its {input_size} channels down to {self.__input_size}.",
                RuntimeWarning,
            )
            if self.__batch_first:
                self.project = nn.Linear(input_size, self.__input_size)
            else:
                self.project = nn.Sequential(
                    Rearrange("seq_len batch_size input_size -> batch_size seq_len input_size"),
                    nn.Linear(input_size, self.__input_size),
                    Rearrange("batch_size seq_len input_size -> seq_len batch_size input_size"),
                )
        else:
            self.project = nn.Identity()

        ignored = [key for key in kwargs if key != "activation"]
        if ignored:
            warnings.warn(
                f"`Transformer` reads `activation` only of its keyword arguments; "
                f"it ignores the others: {', '.join(repr(key) for key in ignored)}.",
                RuntimeWarning,
            )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.__input_size,
            nhead=self.__num_heads,
            dim_feedforward=self.__hidden_size,
            dropout=dropout,
            norm_first=norm_first,
            batch_first=self.__batch_first,
            activation=kwargs.get("activation", "relu"),
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.__num_layers,
            norm=nn.LayerNorm(self.__input_size) if norm_first else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the transformer feature extractor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor,
            of shape ``(seq_len, batch_size, input_size)`` if `batch_first` is False,
            else ``(batch_size, seq_len, input_size)``.

        Returns
        -------
        torch.Tensor
            Output tensor,
            of shape ``(seq_len, batch_size, input_size)`` if `batch_first` is False,
            else ``(batch_size, seq_len, input_size)``.

        """
        x = self.project(x)
        return self.encoder(x)

    def compute_output_shape(
        self, seq_len: Optional[int] = None, batch_size: Optional[int] = None
    ) -> Sequence[Union[int, None]]:
        """Compute the output shape of the transformer feature extractor.

        Parameters
        ----------
        seq_len : int, optional
            Length of the input tensor.
        batch_size : int, optional
            Batch size of the input tensor.

        Returns
        -------
        output_shape : sequence
            Output shape of the transformer feature extractor.

        """
        if self.__batch_first:
            return (batch_size, seq_len, self.__input_size)
        else:
            return (seq_len, batch_size, self.__input_size)

    @property
    def batch_first(self) -> bool:
        return self.__batch_first
