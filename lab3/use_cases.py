"""Lab 3 - the use case: Lab 2's data and model. The run setting `use-case` picks one, the same for every site."""
from lab2.detection.data import load_data as load_images
from lab2.detection.model import VisionLanguageFM
from lab2.timeseries.data import load_data as load_batches
from lab2.timeseries.model import TimeSeriesFM

USE_CASES = {    # use-case: (load_data -> train, val; the model)
    "timeseries": (load_batches, TimeSeriesFM),      # CHO, Chronos-2; SITE_DATA = dataset_cho/site_X
    "detection": (load_images, VisionLanguageFM),    # WALT, Florence-2; SITE_DATA = WALT_FL/camN
}
