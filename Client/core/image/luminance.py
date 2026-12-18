"""Local boundary color field for fixed-output Klein patches.

Fits clean exterior LAB differences and propagates a smooth field into each
edit region. Original pixels inside the mask are never correction targets.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def local_boundary_color_field(generated, reference, mask, regions=None):
    """Return corrected RGB uint8 pixels, preserving everything outside mask.

    This is the local boundary color field from the offline comparison: a
    12px exterior ring, 600 coarse harmonic iterations, bounded LAB offsets,
    and a monochrome-context chroma guard. Regions in a grouped crop are
    corrected independently; every region excludes the entire grouped mask.
    """
    generated = np.asarray(generated, dtype=np.uint8)
    reference = np.asarray(reference, dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if generated.shape != reference.shape or generated.shape != (*mask.shape, 3):
        raise ValueError("Color-field images and mask must share an RGB crop size")
    if not np.any(mask):
        return generated.copy()
    regions = [mask] if regions is None else regions
    original_lab = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB).astype(np.float32)
    generated_lab = cv2.cvtColor(generated, cv2.COLOR_RGB2LAB).astype(np.float32)
    output_lab = generated_lab.copy()
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth_gray = cv2.GaussianBlur(gray, (0, 0), 2)
    gradient = cv2.magnitude(cv2.Sobel(smooth_gray, cv2.CV_32F, 1, 0, ksize=3)/8,
                             cv2.Sobel(smooth_gray, cv2.CV_32F, 0, 1, ksize=3)/8)
    clean = (np.abs(gray - smooth_gray) < 28) & (gradient < 8)
    # Normalize smoothing over exterior pixels only. Otherwise the original
    # dark lettering bleeds into the sampled background beside a tight glyph
    # mask and biases the correction toward the text we just removed.
    exterior = (~mask).astype(np.float32)
    weights = cv2.GaussianBlur(exterior, (0, 0), 2)[:, :, None]
    exterior_original = cv2.GaussianBlur(original_lab * exterior[:, :, None], (0, 0), 2) / np.maximum(weights, 1e-6)
    exterior_generated = cv2.GaussianBlur(generated_lab * exterior[:, :, None], (0, 0), 2) / np.maximum(weights, 1e-6)
    delta = np.clip(exterior_original - exterior_generated,
                    [-48, -24, -24], [48, 24, 24]).astype(np.float32)
    changed = np.zeros_like(mask)
    for supplied in regions:
        region = np.asarray(supplied, dtype=bool)
        if region.shape != mask.shape:
            raise ValueError("Color-field region must match grouped mask")
        region = region & mask
        if not np.any(region):
            continue
        samples = (cv2.dilate(region.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~mask & clean
        ys, xs = np.where(samples)
        if len(xs) < 24:
            continue
        if len(xs) > 5000:
            keep = np.linspace(0, len(xs)-1, 5000).astype(int)
            ys, xs = ys[keep], xs[keep]
        known = np.zeros_like(mask)
        known[ys, xs] = True
        _, nearest = distance_transform_edt(~known, return_indices=True)
        field = delta[nearest[0], nearest[1]]
        h, w = mask.shape
        scale = min(1., 160 / max(h, w))
        cw, ch = max(8, round(w*scale)), max(8, round(h*scale))
        smooth = cv2.resize(field, (cw, ch), interpolation=cv2.INTER_AREA)
        active = cv2.resize(region.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        kernel = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], np.float32)
        for _ in range(600):
            update = cv2.filter2D(smooth, -1, kernel, borderType=cv2.BORDER_REPLICATE)
            smooth[active] = update[active]
        field = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
        corrected = generated_lab + field
        neutral = np.percentile(np.ptp(reference[ys, xs].astype(np.float32), axis=1), 95) <= 6
        if neutral:
            corrected[:, :, 1:] = 128
        output_lab[region] = np.clip(corrected[region], 0, 255)
        changed |= region
    result = cv2.cvtColor(np.clip(np.rint(output_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    result[~changed] = generated[~changed]
    return result
