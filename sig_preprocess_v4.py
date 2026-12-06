"""Normalize handwriting to 38 px of ink on a white, 48 px high canvas."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from sig_preprocess import CONNECTIVITY, HEIGHT, _flatten_background, _ink_box


def _flat_stroke_scale(mask, ideal_scale):
    """Limit thickening only for short, wide marks dominated by one run per column."""
    height, width = mask.shape
    if width > 168 or width / height < 3.2:
        return ideal_scale
    columns = np.pad(mask.T, ((0, 0), (1, 1)))
    starts = columns[:, 1:] & ~columns[:, :-1]
    counts = starts.sum(axis=1)
    nonempty = counts[counts > 0]
    if (nonempty == 1).sum() * 100 < 85 * len(nonempty):
        return ideal_scale
    # _ink_box already discarded connected components smaller than four pixels.
    if ndimage.label(mask, structure=CONNECTIVITY)[1] > 3:
        return ideal_scale
    edges = np.flatnonzero((columns[:, 1:] != columns[:, :-1]).ravel())
    thickness = float(np.median(edges[1::2] - edges[::2]))
    return min(ideal_scale, 9.5 / thickness)


def prepare_image_v4(image):
    """Return a uint8[48,W] grayscale canvas. Width includes ten white pixels at each edge."""
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        paper = Image.new("RGB", image.size, "white")
        paper.paste(rgba, mask=rgba.getchannel("A"))
        image = paper
    gray = np.asarray(image.convert("L"))
    if not gray.size:
        raise ValueError("Empty image")
    gray, background = _flatten_background(gray, float(np.percentile(gray, 95)))
    bounds = _ink_box(gray, background)
    if bounds is None:
        return np.full((HEIGHT, HEIGHT), 255, dtype=np.uint8)
    x0, y0, x1, y1, mask = bounds
    height, width = mask.shape
    scale = _flat_stroke_scale(mask, 38.0 / height)
    out_height = max(1, round(height * scale))
    out_width = max(1, round(width * scale))
    ink = Image.fromarray(gray[y0:y1, x0:x1]).resize((out_width, out_height), Image.Resampling.BILINEAR)
    result = np.full((HEIGHT, out_width + 20), 255, dtype=np.uint8)
    top = (HEIGHT - out_height) // 2
    result[top:top + out_height, 10:10 + out_width] = np.asarray(ink)
    return result
