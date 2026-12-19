"""Small shared encoder trained from scratch; no restricted pretrained weights."""
import torch
from torch import nn
import torch.nn.functional as F
import cv2
import numpy as np


class MetricEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width in (16, 32, 64, 96):
            layers += [nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width),
                       nn.ReLU(), nn.MaxPool2d(2)]
            channels = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4, 8)), nn.Flatten(),
                                  nn.Linear(96*4*8, 128))

    def forward(self, x):
        return F.normalize(self.head(self.body(x)), dim=1)


def pixels(canvas):
    return (255-cv2.resize(canvas, (192, 128))).astype(np.float32)[None]/255
