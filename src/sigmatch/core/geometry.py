"""Convex polygon intersection in float64, including coincident boundaries."""
import cv2
import numpy as np


def intersection_area(subject, clip):
    subject = np.asarray(subject, np.float64)
    clip = np.asarray(clip, np.float64)
    if cv2.contourArea(clip.astype(np.float32), oriented=True) < 0:
        clip = clip[::-1]

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    output = list(subject)
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        points, output = output, []
        if not points:
            break
        previous = points[-1]
        previous_side = cross(b - a, previous - a)
        for current in points:
            side = cross(b - a, current - a)
            if (side >= -1e-8) != (previous_side >= -1e-8):
                denominator = previous_side - side
                if abs(denominator) > 1e-12:
                    output.append(previous + (current - previous) * previous_side / denominator)
            if side >= -1e-8:
                output.append(current)
            previous, previous_side = current, side
    if len(output) < 3:
        return 0.0
    polygon = np.asarray(output)
    return float(abs(np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1)) -
                     np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1))) / 2)
