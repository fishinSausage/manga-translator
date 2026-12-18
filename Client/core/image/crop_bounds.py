"""OCR crop padding independent of detection, cleanup and render bounds."""
import math


def padded_crop_bbox(bbox, image_size, width_padding_percent=0, height_padding_percent=None):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    width, height = image_size
    if height_padding_percent is None:
        height_padding_percent = width_padding_percent
    dx = math.ceil((x2 - x1) * max(0.0, float(width_padding_percent)) / 100)
    dy = math.ceil((y2 - y1) * max(0.0, float(height_padding_percent)) / 100)
    return (max(0, x1 - dx), max(0, y1 - dy),
            min(width, x2 + dx), min(height, y2 + dy))
