from abc import ABC, abstractmethod

import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


class FoundationModel(ABC):
    """A pretrained model with a LoRA adapter: only the adapter is trained, the pretrained weights stay frozen.

    model = SomeFM(name, **settings)    load the pretrained model `name` (downloaded once, then runs locally)
                                        with an empty adapter
    """

    @abstractmethod
    def evaluate(self, val) -> dict:
        """Score the model on the data to score on: a dict of metrics."""

    @abstractmethod
    def fine_tune(self, train, steps, seed=0):
        """Train the adapter for `steps` steps on the data to fine-tune on."""

    @property
    @abstractmethod
    def adapter(self) -> dict:
        """The adapter's weights, on the CPU: what Lab 3 sends and averages."""

    @abstractmethod
    def set_adapter(self, adapter):
        """Put these adapter weights in the model."""

    @abstractmethod
    def plot(self, train, val, path):
        """Save a figure to `path` that shows the model as is and after fine-tuning on an example."""
