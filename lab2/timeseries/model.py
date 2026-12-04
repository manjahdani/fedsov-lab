"""Time series model: TimeSeriesFM, a FoundationModel (lab2/foundation_model.py) on Chronos-2.

model.evaluate(val) gives {"ade": ...}: the forecast error on the days after the context.
"""
import copy
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from chronos import Chronos2Pipeline
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import TrainerCallback

from lab2.foundation_model import FoundationModel, device
from lab2.timeseries.data import CONTROLS, STATE


def ade(y_true, y_pred, sd):
    """
    Average displacement error: Euclidean distance between forecast and truth per batch and
    forecast day, each variable divided by its sd, averaged over batches and days.

    y_true, y_pred : arrays [batches, days, variables];  sd : array [variables]
    """
    return float(np.sqrt((((y_pred - y_true) / sd) ** 2).sum(-1)).mean())


class StartFrom(TrainerCallback):
    """Chronos' fit() always makes a new adapter: put ours in its place when training starts."""
    def __init__(self, adapter):
        self.adapter = adapter

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        set_peft_model_state_dict(model, self.adapter)


NAMES = {"VCD": "Viable cell density", "Glc": "Glucose", "Gln": "Glutamine", "Amm": "Ammonium", "Lac": "Lactate",
         "DCD": "Dead cell density", "Lysed": "Lysed cells", "Titer": "Titer"}


class TimeSeriesFM(FoundationModel):
    """Chronos-2: forecasts the 8 state variables of a CHO batch from its first `context` days."""
    DAYS = 15
    BATCH_SIZE = 64
    TRAIN_FORECAST = 5      # fine-tune on 5-day forecasts cut anywhere in a batch,
    TRAIN_MIN_PAST = 2      # from 2 days of history on
    LORA_TARGETS = ["self_attention.q", "self_attention.k", "self_attention.v", "self_attention.o",
                    "output_patch_embedding.output_layer"]
    # common scale for the ADE: sd of each state variable over the six sites' training batches
    SCALE = np.array([14.44647, 8.535253, 10.89359, 2.429713, 4.306668, 5.776048, 0.1359478, 977.5639])

    def __init__(self, name="amazon/chronos-2", context=8, rank=8, learning_rate=5e-4):
        """name: a Chronos-2 model on the Hugging Face Hub, or a local folder.
        context: days observed (0 to context-1); the rest, up to day 14, is forecast. 8 to 12."""
        self.context, self.learning_rate = context, learning_rate
        self.lora = {"r": rank, "lora_alpha": 2 * rank, "target_modules": self.LORA_TARGETS}
        self.base = Chronos2Pipeline.from_pretrained(name, device_map=device)
        self.pipeline = self.base
        empty = get_peft_model(copy.deepcopy(self.base.model), LoraConfig(**self.lora))
        self._adapter = {k: v.float().cpu() for k, v in get_peft_model_state_dict(empty).items()}

    @property
    def adapter(self):
        return self._adapter

    def set_adapter(self, adapter):
        self._adapter = adapter
        model = get_peft_model(copy.deepcopy(self.base.model), LoraConfig(**self.lora))
        set_peft_model_state_dict(model, adapter)
        self.pipeline = Chronos2Pipeline(model=model)

    def to_chronos(self, batches, days, training=False):
        """State variables as targets, controls as covariates (planned, so their future is known)."""
        n = len(STATE)
        inputs = []
        for b in batches:
            controls = {name: b[:, n + i] for i, name in enumerate(CONTROLS)}
            inputs.append({
                "target": b[:days, :n].T,
                "past_covariates": {name: c[:days] for name, c in controls.items()},
                "future_covariates": {name: None if training else c[days:] for name, c in controls.items()},
            })
        return inputs

    def forecast(self, pipeline, val):
        """Median forecast of the state variables after day context-1: [batches, days, 8]."""
        quantiles, _ = pipeline.predict_quantiles(self.to_chronos(val, self.context),
                                                  prediction_length=self.DAYS - self.context, quantile_levels=[0.5])
        return torch.stack(quantiles)[..., 0].cpu().numpy().transpose(0, 2, 1)

    def evaluate(self, val):
        return {"ade": ade(val[:, self.context:, :len(STATE)], self.forecast(self.pipeline, val), self.SCALE)}

    def fine_tune(self, train, steps=200, seed=0):
        with tempfile.TemporaryDirectory() as tmp:
            self.pipeline = self.base.fit(
                self.to_chronos(train, self.DAYS, training=True),
                prediction_length=self.TRAIN_FORECAST,
                min_past=self.TRAIN_MIN_PAST,
                finetune_mode="lora",
                lora_config=self.lora,
                learning_rate=self.learning_rate,
                num_steps=steps,
                batch_size=self.BATCH_SIZE,
                output_dir=tmp,
                callbacks=[StartFrom(self.adapter)],
                seed=seed,
            )
        self.pipeline.model.eval()          # fit() leaves it in training mode (dropout on)
        self._adapter = {k: v.float().cpu() for k, v in get_peft_model_state_dict(self.pipeline.model).items()}

    def plot(self, train, val, path):
        """One batch: measured, forecast as is, forecast + LoRA, and the mean of the training batches as the
        reference a model must beat. The ADE of each over all the batches to score on is in the legend."""
        n, c = len(STATE), self.context
        truth = val[:, c:, :n]
        forecasts = {"as is": self.forecast(self.base, val), "+ LoRA": self.forecast(self.pipeline, val),
                     "mean": np.broadcast_to(train[:, c:, :n].mean(0), truth.shape)}
        score = {k: ade(truth, f, self.SCALE) for k, f in forecasts.items()}
        days, future = np.arange(self.DAYS), np.arange(c - 1, self.DAYS)
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        for j, ax in enumerate(axes.flat):
            measured = val[0, :, j]
            ax.axvspan(c - 0.5, self.DAYS - 0.5, color="#F3E3D0", lw=0)
            ax.plot(days, measured, color="#16181D", lw=2.5, label="measured")
            ax.plot(days[c:], forecasts["mean"][0, :, j], color="#B5651D", lw=2, ls=":",
                    label=f"mean of your {len(train)} training batches   ADE {score['mean']:.2f}")
            ax.plot(future, np.r_[measured[c - 1], forecasts["as is"][0, :, j]], color="#8A949B", lw=2, ls="--",
                    marker="o", ms=4, label=f"Chronos-2 as is   ADE {score['as is']:.2f}")
            ax.plot(future, np.r_[measured[c - 1], forecasts["+ LoRA"][0, :, j]], color="#0B7F74", lw=2.5,
                    marker="o", ms=4, label=f"Chronos-2 + LoRA   ADE {score['+ LoRA']:.2f}")
            ax.set_title(NAMES[STATE[j]], loc="left", fontsize=12)
            ax.set_xticks([0, c, self.DAYS - 1], ["day 0", f"day {c}", f"day {self.DAYS - 1}"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#D5DCE0", lw=0.8)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
        fig.text(0.5, 0.005, f"Shaded: the {self.DAYS - c} days forecast from the first {c}.   "
                 "ADE over all the batches you score on, lower is better.", ha="center", color="#4A5866")
        fig.tight_layout(rect=(0, 0.03, 1, 0.93))
        fig.savefig(path, dpi=120)
        plt.close(fig)
