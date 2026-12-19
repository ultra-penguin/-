from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass
class Features:
    points: np.ndarray
    descriptors: np.ndarray
    scales: np.ndarray
    orientations: np.ndarray
    size: tuple[int, int]


class Backend(Protocol):
    name: str
    def extract(self, gray: np.ndarray) -> Features: ...
    def match(self, reference: Features, target: Features) -> np.ndarray: ...
