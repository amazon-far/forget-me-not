import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class CNNObservationEncoder(nn.Module):
    """Encode a flattened depth image or flattened height samples. Input shape [..., C * H * W]."""

    def __init__(self, input_shape, hidden_channels, hidden_dims, checkpoint_size=None, strides=None):
        super().__init__()
        self.input_shape = input_shape
        self.output_dim = hidden_dims[-1]
        self.channels_last = False
        self.checkpoint_size = checkpoint_size

        strides = [1] * len(hidden_channels) if strides is None else list(strides)
        assert len(strides) == len(hidden_channels), "one stride per CNN encoder layer"
        layers = []
        input_channels = input_shape[0]
        height, width = input_shape[1], input_shape[2]
        for output_channels, stride in zip(hidden_channels, strides):
            layers.append(nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=stride, padding=1, padding_mode="replicate"))
            layers.append(nn.ELU())
            input_channels = output_channels
            height, width = (height + stride - 1) // stride, (width + stride - 1) // stride
        self.convolutions = nn.Sequential(*layers)

        layers = []
        input_dim = hidden_channels[-1] * height * width
        for layer_index, output_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(input_dim, output_dim))
            if layer_index == 0:
                layers.append(nn.LayerNorm(output_dim, eps=1e-6))
            layers.append(nn.ELU())
            input_dim = output_dim
        self.projection = nn.Sequential(*layers)

    def forward(self, observation):
        if self.checkpoint_size is not None and self.training and torch.is_grad_enabled():
            latent = torch.cat([checkpoint(self._encode, inputs, use_reentrant=False, preserve_rng_state=False) for inputs in observation.reshape(-1, observation.shape[-1]).split(self.checkpoint_size)])
        else:
            latent = self._encode(observation)
        return latent.reshape(*observation.shape[:-1], self.output_dim)

    def _encode(self, observation):
        inputs = observation.reshape(-1, *self.input_shape)
        if self.channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        features = self.convolutions(inputs)
        return self.projection(features.flatten(1))
