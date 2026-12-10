"""Exact forward graph of the repository's Qwen feature adapter, seed 701.

Uses frozen, target-specific 20-dimensional VLM features. It does not execute
the Qwen image encoder. Class order in the checkpoint is negative/neutral/positive.
"""
import json
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(20)
        self.down = nn.Linear(20, 64)
        self.up = nn.Linear(64, 3)
        self.gate_norm = nn.LayerNorm(20)
        self.gate = nn.Linear(20, 1)
        self.utility = nn.Sequential(nn.LayerNorm(11), nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, features):
        teacher = features[:, 3:6]
        delta = self.up(self.down(F.gelu(self.norm(features))))
        confidence = torch.sigmoid(self.gate(self.gate_norm(features)))
        utility = self.utility(features[:, 9:20]).softmax(-1)
        gate = confidence * utility[:, 2:3]
        return teacher, teacher + gate * delta, utility, confidence, gate, delta


class FeatureEngine:
    def __init__(self, root):
        root = Path(root)
        torch.set_num_threads(2)
        self.model = Adapter()
        checkpoint = torch.load(root / "models/qwen_adapter_seed701.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        self.features = json.loads((root / "models/qwen_features.json").read_text())
        self.x = torch.tensor(self.features["features"], dtype=torch.float32)

    @torch.inference_mode()
    def infer(self, indices):
        start = time.perf_counter()
        teacher, student, utility, confidence, gate, delta = self.model(self.x[indices])
        results = []
        for i in range(len(indices)):
            # The public interface consistently uses Positive/Neutral/Negative.
            results.append({
                "teacher": teacher[i].flip(-1).tolist(),
                "student": student[i].flip(-1).tolist(),
                "utility": utility[i].tolist(),
                "utility_labels": ["Image helpful", "Image harmful", "Other"],
                "confidence": confidence[i].item(),
                "gate": gate[i].item(),
                "raw_residual": delta[i].flip(-1).tolist(),
                "applied_residual": (gate[i] * delta[i]).flip(-1).tolist(),
                "source": "Qwen feature adapter · seed 701",
                "mode": "live_features",
                "utility_note": "This transfer checkpoint was trained with image-helpful / image-harmful / other states; its third output scales the residual.",
                "internals_source": "Direct model outputs",
            })
        elapsed = (time.perf_counter() - start) * 1000
        return results, elapsed
