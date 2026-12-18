"""Repair retained bubble lettering without changing borders or artwork."""
import math

import cv2
import numpy as np
from PIL import Image

from core.inspection import emit_inspection
from utils.exceptions import CleaningError


def large_ink_components(source, bbox, scale=1.):
    """Keep lettering-sized ink components inside a trusted text detection."""
    x0, y0, x1, y1 = bbox
    gray = cv2.cvtColor(source[y0:y1, x0:x1, :3], cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 90).astype(np.uint8), 8)
    minimum_area, minimum_height = max(32, round(128 * scale * scale)), max(14, round(28 * scale))
    candidates = [i for i in range(1, count) if stats[i, 4] >= minimum_area and stats[i, 3] >= minimum_height]
    return gray, labels, stats, candidates


def uniform_background_repair(source, current, domain, scale=1.):
    """Fill source glyphs only when their surrounding bubble is uniformly light.

    Small tone dots stay in the background sample, so a white paper color alone
    cannot misclassify a dotted bubble. Components touching the crop boundary
    or bubble outline are protected. Textured backgrounds use the neural path.
    """
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    inside = cv2.erode(domain.astype(np.uint8), np.ones((max(3, round(5 * scale)),) * 2, np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 210).astype(np.uint8), 8)
    supported, glyphs = np.zeros(gray.shape, bool), np.zeros(gray.shape, bool)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        component = labels == index
        if (x == 0 or y == 0 or x + width == gray.shape[1] or y + height == gray.shape[0]
                or np.mean(inside[component]) < .98):
            continue
        glyphs |= component
        if area >= max(8, round(8 * scale * scale)) and max(width, height) >= max(8, round(8 * scale)):
            supported |= component
    if not supported.any():
        return None
    radius = max(2, round(3 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    sample = inside & ~(cv2.dilate(supported.astype(np.uint8), kernel) > 0)
    if sample.sum() < max(50, round(50 * scale * scale), inside.sum() * .2):
        return None
    background = source[sample].astype(float)
    color = np.median(background, axis=0)
    if color.mean() < 235 or np.percentile(np.max(np.abs(background - color), axis=1), 95) > 4:
        return None
    mask = (cv2.dilate(glyphs.astype(np.uint8), kernel) > 0) & inside
    after = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    if np.count_nonzero(mask & (after < color.mean() - 12)) < max(2, round(2 * scale * scale)):
        return None
    return mask, np.rint(color).astype(np.uint8)


def glyph_repair_mask(gray, labels, stats, seed, candidates, scale=1.):
    """Use SAM-supported strokes; recover nearby detached voiced marks too."""
    core, protected = np.zeros(gray.shape, bool), np.zeros(gray.shape, bool)
    glyph_boxes = []
    selected = set()
    # Short horizontal strokes can belong to a large character even when they
    # do not meet the initial retained-large-letter height threshold.
    components = [i for i in range(1, len(stats)) if stats[i, 4] >= max(32, round(128 * scale * scale))]
    for index in components:
        component = labels == index
        if np.count_nonzero(component & seed) / stats[index, 4] >= .35:
            selected.add(index)
            core |= component
            glyph_boxes.append(stats[index, :4])
    if not glyph_boxes:
        return core, protected
    for index in range(1, len(stats)):
        if index in selected:
            continue
        x, y, width, height, area = stats[index]
        # Small narrow marks above/right of a supported large character. Long
        # border contours cannot qualify, even if they are vertical.
        voiced = (area >= max(24, round(64 * scale * scale)) and height >= max(14, round(18 * scale))
                  and height >= 2 * width and width <= 12 * scale and height <= 70 * scale
                  and area <= 700 * scale * scale and x > 2 and y > 2
                  and x + width < gray.shape[1] - 2 and y + height < gray.shape[0] - 2)
        nearby = any(gx <= x <= gx + gw + 48 * scale and gy - 48 * scale <= y <= gy + gh * .4
                     for gx, gy, gw, gh in glyph_boxes)
        if voiced and nearby:
            selected.add(index)
            core |= labels == index
    for index in components:
        if index not in selected:
            protected |= labels == index
    radius = max(2, round(5 * scale))
    mask = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                     (2 * radius + 1, 2 * radius + 1))) > 0
    protected = cv2.dilate(protected.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return mask & ~protected, protected


def periodic_tone(source, sample):
    """Fit regular screentone from surrounding pixels, with a held-out check.

    Nonperiodic artwork falls back to masked neural inpainting. The fit never
    samples lettering or extrapolates from a small/nearly uniform sample.
    """
    from scipy.optimize import minimize
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(float)
    y, x = np.nonzero(sample)
    if len(x) < 600:
        return None, {}
    values = gray[sample]
    deviation = float(values.std())
    if deviation < 12:
        return None, {}
    # Bound FFT memory independently of long page dimensions.
    shape = tuple(min(2048, 2 ** math.ceil(math.log2(max(256, size * 2)))) for size in gray.shape)
    spectrum = np.abs(np.fft.fft2((gray - values.mean()) * sample, s=shape))
    fy, fx = np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1])
    frequency = np.hypot(fy[:, None], fx[None, :])
    valid = (fy[:, None] > 0) & (frequency > .05) & (frequency < .4)
    scores = np.where(valid, spectrum, 0).ravel()
    indexes = np.argpartition(scores, -min(5000, len(scores)))[-min(5000, len(scores)):]
    peaks = []
    for index in indexes[np.argsort(scores[indexes])[::-1]]:
        iy, ix = np.unravel_index(index, shape)
        vector = np.array([fx[ix], fy[iy]])
        if all(np.linalg.norm(vector - peak) > .025 for peak in peaks):
            peaks.append(vector)
        if len(peaks) == 5:
            break
    if len(peaks) < 2:
        return None, {}
    second = next((peak for peak in peaks[1:] if abs(np.linalg.det(np.array([peaks[0], peak]))) > .008), None)
    if second is None:
        return None, {}
    # Deterministic spatial holdout; cap fitting work for large scans.
    if len(x) > 10000:
        indices = np.linspace(0, len(x) - 1, 10000, dtype=int)
        x, y, values = x[indices], y[indices], values[indices]
    training = np.arange(len(x)) % 5 != 0
    harmonics = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2),
                 (2, 1), (1, 2), (2, -1), (1, -2), (2, 2), (2, -2)]

    def design(xx, yy, vectors):
        first = 2 * np.pi * (vectors[0] * xx + vectors[1] * yy)
        second_phase = 2 * np.pi * (vectors[2] * xx + vectors[3] * yy)
        columns = [np.ones(xx.shape)]
        for i, j in harmonics:
            columns += [np.cos(i * first + j * second_phase), np.sin(i * first + j * second_phase)]
        return np.stack(columns, axis=1)

    def objective(vectors):
        matrix = design(x[training], y[training], vectors)
        coefficients = np.linalg.lstsq(matrix, values[training], rcond=None)[0]
        return float(np.mean((matrix @ coefficients - values[training]) ** 2))

    fit = minimize(objective, np.r_[peaks[0], second], method="Nelder-Mead",
                   options=dict(maxiter=220, xatol=1e-7, fatol=.01))
    matrix = design(x[training], y[training], fit.x)
    coefficients = np.linalg.lstsq(matrix, values[training], rcond=None)[0]
    validation_error = float(np.sqrt(np.mean((design(x[~training], y[~training], fit.x)
                                             @ coefficients - values[~training]) ** 2)))
    detail = dict(policy="periodic_screentone_v1", sample_pixels=len(x),
                  heldout_rmse=validation_error, sample_std=deviation)
    if not math.isfinite(validation_error) or validation_error > min(24., deviation * .58):
        return None, detail
    if np.max(np.ptp(source[sample].astype(float), axis=1)) > 20:
        return None, detail  # Preserve colored backgrounds with the neural backend.
    yy, xx = np.indices(gray.shape)
    fitted = np.empty(gray.size, np.float32)
    # Avoid an image-sized Fourier design matrix for tall/large crops.
    for offset in range(0, gray.size, 20000):
        fitted[offset:offset + 20000] = design(xx.ravel()[offset:offset + 20000],
            yy.ravel()[offset:offset + 20000], fit.x) @ coefficients
    return np.repeat(np.clip(fitted.reshape(gray.shape), 0, 255)[..., None], 3, axis=2).astype(np.uint8), detail


def repair_remaining_bubble_text(current, original, bubbles, *, device, scale=1., cancel_check=None):
    """Repair residual white-caption strokes and confidently retained large glyphs."""
    from core.image.sam_inpaint_mask import segment_glyph_crop
    from core.image.inpainting import LamaMangaInpainter
    from core.ml.model_manager import get_model_manager
    inference_lock = get_model_manager().flux_inference_lock
    result = np.array(current.convert("RGB"))
    source = np.asarray(original.convert("RGB"))
    repaired = 0
    visited = set()
    # Precise text detections run before broad bubble fallback boxes. Once
    # their letters are clean, the fallback must not launch another repair.
    regions = [(bubble, box) for bubble in bubbles for box in bubble.get("text_boxes") or []]
    regions.sort(key=lambda entry: max(0, entry[1][2] - entry[1][0]) * max(0, entry[1][3] - entry[1][1]))
    for bubble, box in regions:
        raw_box = tuple(int(round(float(value))) for value in box)
        if raw_box in visited:
            continue
        visited.add(raw_box)
        margin = max(3, round(4 * scale))
        x0, y0 = max(0, raw_box[0] - margin), max(0, raw_box[1] - margin)
        x1, y1 = min(source.shape[1], raw_box[2] + margin), min(source.shape[0], raw_box[3] + margin)
        if x1 <= x0 or y1 <= y0:
            continue
        bbox = (x0, y0, x1, y1)
        domain = np.asarray(bubble.get("conjoined_parent_mask",
                            bubble.get("sam_mask", np.zeros(source.shape[:2])))) > 0
        if domain.shape != source.shape[:2]:
            continue
        crop = source[y0:y1, x0:x1].copy()
        if cancel_check:
            cancel_check()
        flat = uniform_background_repair(crop, result[y0:y1, x0:x1], domain[y0:y1, x0:x1], scale)
        if flat is not None:
            mask, color = flat
            result[y0:y1, x0:x1][mask] = color
            repaired += 1
            emit_inspection("bubble_text_repair", bbox=bbox,
                report=dict(policy="uniform_bubble_background_v1", background_rgb=color.tolist()),
                images=dict(reference=Image.fromarray(crop),
                    glyph_mask=Image.fromarray(mask.astype(np.uint8) * 255),
                    reconstructed=Image.fromarray(result[y0:y1, x0:x1])))
            continue
        gray, labels, stats, candidates = large_ink_components(source, bbox, scale)
        # A broad bubble fallback includes its frame. Retained outline ink is
        # not a reason to invoke SAM after precise caption cleanup succeeded.
        inside = cv2.erode(domain[y0:y1, x0:x1].astype(np.uint8),
                          np.ones((max(3, round(5 * scale)),) * 2, np.uint8)) > 0
        candidates = [i for i in candidates if np.mean(inside[labels == i]) >= .98]
        if not candidates:
            continue
        after = cv2.cvtColor(result[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        retained = [i for i in candidates if np.mean(after[labels == i] < 110) > .55]
        if not retained:
            continue
        if cancel_check:
            cancel_check()
        # A modest focused context finds decorative text missed at page scale.
        padding = max(16, round(24 * scale))
        focus = (max(0, x0 - padding), max(0, y0 - padding),
                 min(source.shape[1], x1 + padding), min(source.shape[0], y1 + padding))
        # Share the same GPU lock as Mode 11 and the original bubble
        # inpainter; two page workers must not load SAM alongside Flux.
        with inference_lock:
            if cancel_check:
                cancel_check()
            logits = segment_glyph_crop(original.crop(focus), str(device))
        seed = logits[y0 - focus[1]:y1 - focus[1], x0 - focus[0]:x1 - focus[0]] >= math.log(.2 / .8)
        # Once a region needs repair, include all its original glyphs. Only
        # repairing still-black fragments leaves white letter-shaped holes
        # produced by the first cleanup pass and can miss detached marks.
        mask, protected = glyph_repair_mask(gray, labels, stats, seed, candidates, scale)
        if not mask.any():
            continue
        # Sample the true bubble interior, away from outlines and all ink.
        sample = cv2.erode(domain[y0:y1, x0:x1].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        exclusion = mask | seed | protected
        sample &= ~(cv2.dilate(exclusion.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0)
        # An overlapping caption can contribute large flat white areas to
        # the parent contour. Sample textured neighborhoods only for tone
        # fitting; the masked neural fallback handles other backgrounds.
        gray_float = gray.astype(np.float32)
        mean = cv2.blur(gray_float, (11, 11))
        local_std = np.sqrt(np.maximum(0, cv2.blur(gray_float ** 2, (11, 11)) - mean ** 2))
        sample &= local_std > 12
        tone, report = periodic_tone(crop, sample)
        if tone is None:
            # Mask-conditioned LaMa cannot decide to retain the lettering as artwork.
            with inference_lock:
                if cancel_check:
                    cancel_check()
                model = LamaMangaInpainter(device=device)
                try:
                    tone = np.asarray(model.inpaint_mask(Image.fromarray(crop), mask, strict_mask_clipping=True))
                finally:
                    model.unload_models()
            report["policy"] = "masked_lama_residual_v1"
        result[y0:y1, x0:x1][mask] = tone[mask]
        if np.mean(cv2.cvtColor(tone, cv2.COLOR_RGB2GRAY)[mask] < 90) > .45:
            raise CleaningError("Large speech-bubble lettering remained after focused cleanup.")
        repaired += 1
        emit_inspection("bubble_text_repair", bbox=bbox, report=report, images=dict(
            reference=Image.fromarray(crop), glyph_mask=Image.fromarray(mask.astype(np.uint8) * 255),
            reconstructed=Image.fromarray(result[y0:y1, x0:x1])))
    output = Image.fromarray(result).convert(current.mode)
    if "A" in current.getbands():
        output.putalpha(current.getchannel("A"))
    return output, repaired
