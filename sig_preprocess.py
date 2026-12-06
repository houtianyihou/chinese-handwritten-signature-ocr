"""Ink-aware resizing onto a white 48 px canvas; bucket padding is applied downstream."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

HEIGHT = 48
MAX_WIDTH = 3200
CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


def _flatten_background(gray, background):
    h, w = gray.shape
    side = max(1, min(18, min(h, w) // 6))
    corners = [gray[:side, :side], gray[-side:, :side], gray[:side, -side:], gray[-side:, -side:]]
    levels = [float(np.median(corner)) for corner in corners]
    if background >= 235 and max(levels) - min(levels) <= 25:
        return gray, background
    # Closing estimates the paper behind strokes. Include a light boundary so
    # very tightly cropped strokes that fill the tiny input are not normalized away.
    radius = max(5, min(151, (min(h, w) // 3) | 1))
    field = ndimage.grey_closing(gray, size=(radius, radius), mode="nearest")
    # White narrow strokes outside of a darker background should not brighten the ink.
    field = np.maximum(field, max(165, round(background * 0.85)))
    photo = 255.0 * gray.astype(np.float32) / np.maximum(1, field)
    gray = np.clip(photo, 0, 255).astype(np.uint8)
    return gray, float(np.percentile(gray, 95))


def _ink_box(gray, background):
    mask = gray < min(242, max(175, round(background - 15)))
    components, count = ndimage.label(mask, structure=CONNECTIVITY)
    if not count:
        return None
    areas = np.bincount(components.ravel())
    keep = areas >= 4
    keep[0] = False
    mask = keep[components]
    xs = np.flatnonzero(np.any(mask, axis=0))
    ys = np.flatnonzero(np.any(mask, axis=1))
    if not len(xs):
        return None
    x0, x1 = int(xs[0]), int(xs[-1] + 1)
    y0, y1 = int(ys[0]), int(ys[-1] + 1)
    return x0, y0, x1, y1, mask[y0:y1, x0:x1]


def prepare_image_v2(image):
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        paper = Image.new("RGB", rgba.size, "white")
        paper.paste(rgba, mask=rgba.getchannel("A"))
        image = paper
    gray = np.asarray(image.convert("L"))
    if not gray.size:
        raise ValueError("Empty image")
    gray, bg = _flatten_background(gray, float(np.percentile(gray, 95)))
    info = _ink_box(gray, bg)
    if info is None:
        return np.full((HEIGHT, HEIGHT), 255, dtype=np.uint8)
    x0, y0, x1, y1, mask = info
    ink_h, ink_w = mask.shape
    # Run starts and ends paired in column-major order, including edge-touching ink.
    columns = np.pad(mask.T, ((0, 0), (1, 1)))
    transitions = np.flatnonzero((columns[:, 1:] != columns[:, :-1]).ravel())
    runs = transitions[1::2] - transitions[::2]
    stroke = float(np.median(runs))
    ideal = 38.0 / ink_h
    flat = ideal * stroke > 9.5
    src_h, src_w = gray.shape
    if src_h == HEIGHT and y0 >= 3 and src_h-y1 >= 3 and not flat and ink_w <= MAX_WIDTH-20:
        if x0 >= 3 and src_w-x1 >= 3 and src_w <= MAX_WIDTH:
            return gray.copy()
        result = np.full((HEIGHT, ink_w + 20), 255, dtype=np.uint8)
        result[:, 10:10+ink_w] = gray[:, x0:x1]
        return result
    scale = min(ideal, 9.5/max(1.0, stroke), (MAX_WIDTH-20)/ink_w)
    h = max(1, min(HEIGHT, round(ink_h*scale)))
    w = max(1, round(ink_w*scale))
    piece = Image.fromarray(gray[y0:y1, x0:x1]).resize((w, h), Image.Resampling.BILINEAR)
    result = np.full((HEIGHT, w+20), 255, dtype=np.uint8)
    top = (HEIGHT-h)//2
    result[top:top+h, 10:10+w] = np.asarray(piece)
    return result
