import os

import torch

# ---- Your data and model: keep one block, comment out the other --------------
# Time series: forecast your bioreactor batches with Chronos-2 (SITE_DATA = dataset_cho/site_X)
from lab2.timeseries.data import load_data, load_test
from lab2.timeseries.model import TimeSeriesFM as Model
NAME = "amazon/chronos-2"
SETTINGS = dict(context=8,              # days observed before the forecast: 8 to 12
                rank=8,                 # LoRA rank: try 2, 8, 32
                learning_rate=5e-4)
STEPS = 200                             # fine-tuning steps

# Detection: find the vehicles in your camera's images with Florence-2 (SITE_DATA = WALT_FL/camN)
# Cameras cam4 to cam8 are video bursts: their images to score on nearly repeat the training ones,
# so their scores after LoRA are too optimistic.
# from lab2.detection.data import load_data, load_test
# from lab2.detection.model import VisionLanguageFM as Model
# NAME = "florence-community/Florence-2-base"    # or Florence-2-large
# SETTINGS = dict(rank=16,              # LoRA rank: try 4, 16, 64
#                 learning_rate=1e-4)
# STEPS = 400                           # fine-tuning steps: 10 passes over your 40 images

DATA = os.environ.get("SITE_DATA", "/data")  # your site's folder
SEED = 0

torch.manual_seed(SEED)
train, val = load_data(DATA)            # 1. your data: to fine-tune on, to score on (validation: to choose your settings)
test = load_test(DATA)                  #    and the part kept for the final score
model = Model(NAME, **SETTINGS)         # 2. the pretrained model, with an empty LoRA adapter (lab2/foundation_model.py)
print("as is:  val", model.evaluate(val), "test", model.evaluate(test))   # 3. score it
model.fine_tune(train, STEPS, SEED)     # 4. train the adapter on your data
print("+ LoRA: val", model.evaluate(val), "test", model.evaluate(test))   # 5. score again
model.plot(train, val, "lab2.png")      # 6. see it on an example
print("figure: lab2.png")
