"""Detection model: VisionLanguageFM, a FoundationModel (lab2/foundation_model.py) on Florence-2.

model.evaluate(val) gives {"map50_95": ..., "map50": ...}: how well it finds the vehicles.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torchmetrics.detection import MeanAveragePrecision
from transformers import AutoModelForImageTextToText, AutoProcessor

from lab2.foundation_model import FoundationModel, device


def detection_map(predictions, targets):
    """
    mAP50-95 and mAP50, as in Maidam's detection test().

    predictions : list of dicts {"boxes": [N, 4] xyxy, "scores": [N], "labels": [N]}, one per image
    targets     : list of dicts {"boxes": [M, 4] xyxy, "labels": [M]}, one per image
    """
    metric = MeanAveragePrecision(iou_type="bbox")
    metric.update(predictions, targets)
    results = metric.compute()
    return results["map"].item(), results["map_50"].item()


class VisionLanguageFM(FoundationModel):
    """Florence-2 base (0.23B vision-language model): finds the vehicles in a camera image."""
    TASK = "<OD>"           # Florence-2 prompt for object detection
    SIZE = 800              # the loader resizes every image to 800 x 800
    VEHICLES = {"car", "truck", "bus", "van", "motorcycle", "vehicle", "taxi", "suv", "minivan", "jeep",
                "pickup truck", "land vehicle", "motorbike", "bicycle"}
    LORA_TARGETS = r".*language_model\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$"   # the text decoder only

    def __init__(self, name="florence-community/Florence-2-base", rank=16, learning_rate=1e-4):
        """name: a Florence-2 model on the Hugging Face Hub (base or large), or a local folder."""
        self.learning_rate = learning_rate
        self.processor = AutoProcessor.from_pretrained(name)
        model = AutoModelForImageTextToText.from_pretrained(name).to(device)
        self.model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank,
                                                      target_modules=self.LORA_TARGETS))

    @property
    def adapter(self):
        return {k: v.float().cpu() for k, v in get_peft_model_state_dict(self.model).items()}

    def set_adapter(self, adapter):
        set_peft_model_state_dict(self.model, adapter)

    def inputs(self, images):
        """The loader gives images as tensors in [0, 1], so no rescaling."""
        return self.processor(images=images, text=[self.TASK] * len(images), do_rescale=False,
                              return_tensors="pt").to(device)

    def answer(self, boxes):
        """The text Florence-2 should write for one image: 'car' and 4 location tokens per box (0-999)."""
        locations = (boxes / self.SIZE).clamp(0, 0.999) * 1000
        return "".join("car" + "".join(f"<loc_{int(v)}>" for v in box) for box in locations.tolist())

    @torch.no_grad()
    def detect(self, images):
        """The vehicle boxes Florence-2 finds in each image: a [N, 4] xyxy tensor per image."""
        self.model.eval()
        ids = self.model.generate(**self.inputs(images), max_new_tokens=512, num_beams=1, do_sample=False)
        found = []
        for text in self.processor.batch_decode(ids, skip_special_tokens=False):
            result = self.processor.post_process_generation(text, task=self.TASK, image_size=(self.SIZE, self.SIZE))[self.TASK]
            boxes = [b for b, label in zip(result["bboxes"], result["labels"]) if label.strip().lower() in self.VEHICLES]
            found.append(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
        return found

    @torch.no_grad()
    def evaluate(self, val):
        self.model.eval()
        predictions, targets = [], []
        for images, batch_targets in val:
            for boxes, target in zip(self.detect(images), batch_targets):
                # Florence-2 gives no confidence scores: every box counts with score 1
                predictions.append({"boxes": boxes, "scores": torch.ones(len(boxes)),
                                    "labels": torch.ones(len(boxes), dtype=torch.long)})
                targets.append({"boxes": target["boxes"], "labels": target["labels"]})
        map50_95, map50 = detection_map(predictions, targets)
        return {"map50_95": map50_95, "map50": map50}

    def fine_tune(self, train, steps=400, seed=0):
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.learning_rate)
        self.model.train()
        step = 0
        while step < steps:
            for images, batch_targets in train:
                labels = self.processor.tokenizer([self.answer(t["boxes"]) for t in batch_targets],
                                                  padding=True, return_tensors="pt").input_ids
                labels[labels == self.processor.tokenizer.pad_token_id] = -100      # no loss on padding
                loss = self.model(**self.inputs(images), labels=labels.to(device)).loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                if step == steps:
                    break

    def plot(self, train, val, path):
        """One image to score on: the true boxes, those found as is and those found + LoRA."""
        images, targets = next(iter(val))
        with self.model.disable_adapter():
            as_is = self.detect(images)[0]
        tuned = self.detect(images)[0]
        fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
        for ax, title, boxes, color, style in [
                (axes[0], f"true boxes: {len(targets[0]['boxes'])}", targets[0]["boxes"], "#16181D", "-"),
                (axes[1], f"Florence-2 as is: {len(as_is)} found", as_is, "#E4572E", "--"),
                (axes[2], f"Florence-2 + LoRA: {len(tuned)} found", tuned, "#0B7F74", "-")]:
            ax.imshow(images[0].permute(1, 2, 0).cpu())
            for x1, y1, x2, y2 in boxes.tolist():
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, ls=style, lw=2.5))
            ax.set_title(title, loc="left", fontsize=13)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        plt.close(fig)
