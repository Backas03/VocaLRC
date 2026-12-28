import os
from bisect import bisect_left
from itertools import groupby
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from vocalrc.model import FRAME_SECONDS

FILE = "voice.pt"
LAYERS = (8, 16, 24)
WIDTH = 64
REACH = 9
QUIET_FRAMES = 3


class VoiceHead(nn.Module):
    def __init__(self, d_model, layers=LAYERS, width=WIDTH, base=None):
        super().__init__()
        self.base = base
        self.layers = tuple(layers)
        self.mix = nn.Parameter(torch.zeros(len(self.layers)))
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, width)
        self.drop = nn.Dropout(0.2)
        self.conv = nn.Conv1d(width, width, REACH, padding=REACH // 2)
        self.out = nn.Linear(width, 1)

    def forward(self, states):
        last = len(states) - 1
        weights = torch.softmax(self.mix, 0)
        mixed = sum(weight * states[min(index, last)] for weight, index in zip(weights, self.layers))
        x = self.drop(self.proj(self.norm(mixed)))
        x = x + F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.out(x)[..., 0]

    def save(self, folder):
        meta = {"d_model": self.proj.in_features, "layers": self.layers, "width": self.proj.out_features, "base": self.base}
        temp = Path(folder) / (FILE + ".tmp")
        torch.save({"meta": meta, "state": {key: value.detach().cpu() for key, value in self.state_dict().items()}}, temp)
        os.replace(temp, Path(folder) / FILE)

    @classmethod
    def load(cls, folder):
        path = Path(folder) / FILE
        if not path.is_file():
            return None
        saved = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(**saved["meta"])
        head.load_state_dict(saved["state"])
        return head.eval()


class Voice:
    def __init__(self, sung, start=0.0):
        self.start = start
        self.stops = []
        frame = 0
        for voiced, run in groupby(sung):
            count = len(list(run))
            if not voiced and count >= QUIET_FRAMES:
                self.stops += range(frame, frame + count)
            frame += count
        self.stops.append(frame)

    def place(self, time):
        return bisect_left(self.stops, int((time - self.start) / FRAME_SECONDS))

    def rest(self, since, until):
        return (self.place(until) - self.place(since)) * FRAME_SECONDS

    def held(self, time):
        place = self.place(time)
        return max(time, self.start + self.stops[place] * FRAME_SECONDS) if place < len(self.stops) else time
