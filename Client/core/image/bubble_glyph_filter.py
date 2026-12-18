"""Keep colored lettering with a white halo out of speech-bubble protection."""
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from core.inspection import emit_inspection


def colored_outline_candidate(source, domain, scale=1.):
    """Cheap source-only gate; ordinary bubbles and colored fills stay intact."""
    domain = np.asarray(domain, bool)
    if domain.sum() < max(100, round(100 * scale * scale)):
        return None
    hsv = cv2.cvtColor(source, cv2.COLOR_RGB2HSV)
    colored = domain & (hsv[..., 1] >= 80) & (hsv[..., 2] >= 90)
    white = domain & (hsv[..., 1] <= 45) & (hsv[..., 2] >= 225)
    if not .2 <= colored.sum() / domain.sum() <= .6 or white.sum() / domain.sum() < .2:
        return None
    hues = hsv[..., 0][colored].astype(int)
    hue = int(np.bincount(hues, minlength=180).argmax())
    delta = np.abs(hsv[..., 0].astype(int) - hue)
    ink = colored & (np.minimum(delta, 180 - delta) <= 10)
    if ink.sum() / colored.sum() < .8:
        return None
    radius = max(2, round(3 * scale))
    ring = (cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
            (2 * radius + 1,) * 2)) > 0) & domain & ~ink
    if ring.sum() < 30 or np.mean(white[ring]) < .6:
        return None
    # A true outlined bubble encloses its lettering. A dark jacket behind a
    # white glyph halo reaches the crop edge and is not an enclosing frame.
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    contours, hierarchy = cv2.findContours((gray < 100).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            parent = hierarchy[0, index, 3]
            if parent < 0 or cv2.contourArea(contour) < domain.sum() * .5:
                continue
            x, y, width, height = cv2.boundingRect(contours[parent])
            if x == 0 or y == 0 or x + width == gray.shape[1] or y + height == gray.shape[0]:
                continue
            enclosed = np.zeros(domain.shape, np.uint8)
            cv2.drawContours(enclosed, [contour], -1, 1, cv2.FILLED)
            if np.mean(enclosed[ink]) >= .9:
                return None
    return ink


def glyph_matches_bubble(domain, ink, glyph, white, scale=1.):
    """A glyph halo follows its strokes tightly; a real bubble has spare space."""
    if not np.any(ink) or not np.any(domain):
        return False, {}
    ys, xs = np.where(ink)
    radius = max(3, math.ceil(min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * .18)) + max(1, round(scale))
    covered = distance_transform_edt(~glyph) <= radius
    white = np.asarray(white, bool) & domain
    if not white.any():
        return False, {}
    report = dict(colored_glyph_agreement=float(np.mean(glyph[ink])),
        white_halo_coverage=float(np.mean(covered[white])), halo_radius=radius,
        exterior_fraction=float(np.mean(~(white | ink)[domain])))
    return (report['colored_glyph_agreement'] >= .8 and report['white_halo_coverage'] >= .95
            and report['exterior_fraction'] >= .08), report


def filter_outlined_glyph_bubbles(image, bubbles, *, device, scale=1., cancel_check=None):
    """Reject only source-color, focused-SAM and tight-halo confirmed lettering."""
    from core.image.sam_inpaint_mask import segment_glyph_crop
    from core.ml.model_manager import get_model_manager
    source = np.asarray(image.convert('RGB'))
    kept, rejected = [], []
    for bubble in bubbles:
        mask = bubble.get('sam_mask')
        if mask is None or bubble.get('conjoined_parent_mask') is not None:
            kept.append(bubble)
            continue
        domain = np.asarray(mask) > 0
        if domain.shape != source.shape[:2]:
            kept.append(bubble)
            continue
        ys, xs = np.where(domain)
        if not len(xs):
            kept.append(bubble)
            continue
        padding = max(8, round(12 * scale))
        x0, y0 = max(0, int(xs.min()) - padding), max(0, int(ys.min()) - padding)
        x1, y1 = min(image.width, int(xs.max()) + padding + 1), min(image.height, int(ys.max()) + padding + 1)
        crop_domain = domain[y0:y1, x0:x1]
        ink = colored_outline_candidate(source[y0:y1, x0:x1], crop_domain, scale)
        if ink is None:
            kept.append(bubble)
            continue
        if cancel_check:
            cancel_check()
        try:
            with get_model_manager().flux_inference_lock:
                if cancel_check:
                    cancel_check()
                logits = segment_glyph_crop(image.crop((x0, y0, x1, y1)), str(device))
        except Exception as exc:
            # An unavailable diagnostic model must never remove bubble protection.
            kept.append(bubble)
            emit_inspection('bubble_glyph_filter_skipped', bbox=bubble['bbox'], error_type=type(exc).__name__)
            continue
        glyph = logits >= math.log(.2 / .8)
        hsv = cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
        white = (hsv[..., 1] <= 45) & (hsv[..., 2] >= 225)
        matched, report = glyph_matches_bubble(crop_domain, ink, glyph, white, scale)
        if not matched:
            kept.append(bubble)
            continue
        rejected.append(dict(bbox=bubble['bbox'], policy='colored_glyph_halo_v1', **report))
    if rejected:
        emit_inspection('bubble_glyph_rejection', items=rejected)
    return kept, rejected
