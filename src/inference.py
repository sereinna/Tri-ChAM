"""Reusable frozen prediction and held-out evaluation."""

import numpy as np
import torch

from .data import read_data, validate_data, vocabulary
from .features import DESCRIPTOR_NAMES, ESMEncoder, FeatureData
from .metrics import classification_metrics
from .model import TriChAM


@torch.inference_mode()
def probabilities(model, data, rows, device):
    """Evaluate prepared molecular features without changing their preprocessing."""
    model.eval()
    return np.concatenate(
        [
            model(batch, values).logit.sigmoid().cpu().numpy()
            for _, batch, values in data.batches(rows, device)
        ]
    )


class Predictor:
    """Keep the classifier and frozen ESM encoder loaded across candidate batches.

    ``predict`` scores every supplied row. Test-split selection belongs to the
    file-based ``predict`` function below, so generation batches are not filtered.
    """

    def __init__(self, checkpoint, device="cpu", esm_checkpoint=None):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["vocabulary"] != vocabulary() or saved["descriptor_names"] != list(
            DESCRIPTOR_NAMES
        ):
            raise ValueError("The checkpoint and input feature definitions differ")
        self.model = TriChAM(
            max(saved["vocabulary"].values()) + 1, saved["numerical_metadata"]
        ).to(self.device)
        self.model.load_state_dict(saved["model_state"], strict=True)
        self.model.eval().requires_grad_(False)
        self.statistics = saved["statistics"]
        self.threshold = saved["threshold"]
        self.esm = ESMEncoder(esm_checkpoint, self.device)
        self.esm.model.requires_grad_(False)

    @torch.inference_mode()
    def predict(self, frame):
        """Return molecule identifiers, probabilities and thresholded predictions."""
        frame = validate_data(frame).reset_index(drop=True)
        data = FeatureData(frame, device=self.device, esm_encoder=self.esm)
        data.standardize(statistics=self.statistics)
        scores = probabilities(self.model, data, np.arange(len(frame)), self.device)
        result = frame[
            [name for name in ["uid", "smiles", "label"] if name in frame]
        ].copy()
        result["probability"] = scores
        result["prediction"] = (scores >= self.threshold).astype(int)
        return result


def predict(data_path, checkpoint, device="cpu", esm_checkpoint=None):
    """Evaluate test rows when a split column exists; otherwise score every row."""
    frame = read_data(data_path)
    if "split" in frame:
        frame = frame.loc[frame.split.eq("test")].reset_index(drop=True)
        if frame.empty:
            raise ValueError("No test rows in the supplied table")
    predictor = Predictor(checkpoint, device, esm_checkpoint)
    result = predictor.predict(frame)
    metrics = (
        classification_metrics(
            frame.label.to_numpy(), result.probability.to_numpy(), predictor.threshold
        )
        if "label" in frame
        else {}
    )
    return result, metrics
