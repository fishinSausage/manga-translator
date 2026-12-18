"""Bounded non-glyph correction and aggressive harmonic glyph reconstruction."""
from dataclasses import dataclass
import inspect
import math
import time

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg


@dataclass(frozen=True)
class KleinRepairPolicy:
    enabled: bool = True
    sam_threshold: float = .20
    glyph_guard: int = 2

    def __post_init__(self):
        if not math.isfinite(self.sam_threshold) or not 0 < self.sam_threshold < 1:
            raise ValueError("SAM probability threshold must be between 0 and 1")
        if int(self.glyph_guard) != self.glyph_guard or not 0 <= self.glyph_guard <= 16:
            raise ValueError("Glyph guard must be an integer between 0 and 16")


def lab_pixels(image):
    return cv2.cvtColor(np.asarray(image, np.float32) / 255., cv2.COLOR_RGB2LAB)


def pixel_differences(reference, output):
    delta = lab_pixels(output) - lab_pixels(reference)
    return np.abs(delta[..., 0]), np.linalg.norm(delta[..., 1:], axis=2)


def pixel_metrics(reference, output, non_glyph, policy):
    brightness, color = pixel_differences(reference, output)
    count = int(non_glyph.sum())
    violations = non_glyph & ((brightness > policy.brightness_limit) | (color > policy.color_limit))
    return dict(samples=count, violations=int(violations.sum()), passed=bool(count) and not violations.any(),
                max_brightness=float(brightness[non_glyph].max()) if count else None,
                max_color=float(color[non_glyph].max()) if count else None)


def project_non_glyph(reference, generated, non_glyph, policy):
    """Leave passing RGB bytes untouched; project failures into the Lab bounds."""
    original = np.asarray(reference, np.uint8)
    output = np.asarray(generated, np.uint8).copy()
    ref_lab, out_lab = lab_pixels(original), lab_pixels(output)
    l = policy.brightness_limit
    projected = out_lab.copy()
    projected[..., 0] = np.clip(out_lab[..., 0], ref_lab[..., 0]-l, ref_lab[..., 0]+l)
    ab_delta = out_lab[..., 1:] - ref_lab[..., 1:]
    length = np.linalg.norm(ab_delta, axis=2)
    scale = np.minimum(1., policy.color_limit / np.maximum(length, 1e-12))
    projected[..., 1:] = ref_lab[..., 1:] + ab_delta * scale[..., None]
    failed = non_glyph & ((np.abs(out_lab[..., 0]-ref_lab[..., 0]) > l) | (length > policy.color_limit))
    converted = cv2.cvtColor(projected, cv2.COLOR_LAB2RGB)
    output[failed] = np.clip(np.rint(converted[failed]*255), 0, 255).astype(np.uint8)
    fallback_pixels = 0
    # Quantization/gamut can push a projected pixel back over the limit.
    # Contract only these pixels; never round-trip already-passing pixels.
    for _ in range(8):
        brightness, color = pixel_differences(original, output)
        failed = non_glyph & ((brightness > l) | (color > policy.color_limit))
        if not failed.any():
            break
        output[failed] = np.rint((output[failed].astype(np.float32)+original[failed])/2).astype(np.uint8)
    brightness, color = pixel_differences(original, output)
    failed = non_glyph & ((brightness > l) | (color > policy.color_limit))
    fallback_pixels = int(failed.sum())
    output[failed] = original[failed]
    return output, fallback_pixels


def harmonic_background(image, glyph, non_glyph, cancel_check=None):
    """Four-neighbor Dirichlet reconstruction; original lettering is never sampled."""
    if cancel_check:
        cancel_check()
    h, w = glyph.shape
    ys, xs = np.where(glyph)
    n = len(xs)
    if not n or not non_glyph.any():
        raise ValueError("No usable glyph background boundary")
    index = np.full((h, w), -1, np.int32)
    index[ys, xs] = np.arange(n)
    lab = lab_pixels(image)
    diagonal = np.zeros(n, np.float64)
    rhs = np.zeros((n, 3), np.float64)
    boundary_counts = np.zeros(n, np.int32)
    rows, cols, values = [], [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys+dy, xs+dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        ids = np.flatnonzero(valid)
        adjacent = index[ny[valid], nx[valid]]
        unknown = adjacent >= 0
        connected = ids[unknown]
        diagonal[connected] += 1
        rows.extend(connected.tolist()); cols.extend(adjacent[unknown].tolist())
        values.extend([-1.]*len(connected))
        known = non_glyph[ny[valid], nx[valid]]
        boundary = ids[known]
        diagonal[boundary] += 1
        boundary_counts[boundary] += 1
        rhs[boundary] += lab[ny[boundary], nx[boundary]]
    _, labels = cv2.connectedComponents(glyph.astype(np.uint8), connectivity=4)
    weights = np.bincount(labels[ys, xs], weights=boundary_counts)
    if np.any(weights[1:] == 0):
        raise ValueError("Glyph component has no usable non-glyph boundary")
    rows.extend(range(n)); cols.extend(range(n)); values.extend(diagonal.tolist())
    matrix = coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    _, nearest = distance_transform_edt(~non_glyph, return_indices=True)
    initial = lab[nearest[0][ys, xs], nearest[1][ys, xs]]
    iterations = []
    for channel in range(3):
        counter = [0]
        def callback(_):
            counter[0] += 1
            if cancel_check and counter[0] % 16 == 0:
                cancel_check()
        tolerance = dict(rtol=1e-5, atol=1e-4) if "rtol" in inspect.signature(cg).parameters else dict(tol=1e-5)
        solution, info = cg(matrix, rhs[:, channel], x0=initial[:, channel], maxiter=800,
                            callback=callback, **tolerance)
        if info != 0 or not np.isfinite(solution).all():
            raise ValueError("Glyph background solver did not converge")
        lab[ys, xs, channel] = solution
        iterations.append(counter[0])
    reconstructed = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    output = np.asarray(image, np.uint8).copy()
    output[glyph] = np.clip(np.rint(reconstructed[glyph]*255), 0, 255).astype(np.uint8)
    return output, iterations


def heatmap(values, limit):
    normalized = np.clip(values / limit, 0, 2) / 2
    colored = cv2.applyColorMap(np.rint(normalized*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))


class RepairSession:
    """Input segmentation is reused only within this exact crop's seed attempts."""
    def __init__(self, inference_input, reference, replacement, quality, policy, device, lock, cancel_check=None):
        self.inference_input = inference_input
        self.reference = reference.convert("RGB")
        self.replacement = np.asarray(replacement, bool)
        self.quality, self.policy, self.device, self.lock = quality, policy, device, lock
        self.cancel_check = cancel_check
        self.input_logits = None
        self.input_error = None

    def _segment(self, image):
        from core.image.sam_inpaint_mask import segment_glyph_crop
        if self.cancel_check:
            self.cancel_check()
        with self.lock:
            logits = segment_glyph_crop(image, str(self.device))
        return cv2.resize(logits, self.reference.size, interpolation=cv2.INTER_LINEAR)

    def repair(self, generated):
        started = time.perf_counter()
        report = dict(status="skipped", threshold=self.policy.sam_threshold, glyph_guard=self.policy.glyph_guard,
                      input_sam_seconds=0., output_sam_seconds=0., correction_seconds=0., input_reused=self.input_logits is not None)
        images = dict(reference=self.reference)
        try:
            if self.cancel_check:
                self.cancel_check()
            if self.input_logits is None and self.input_error is None:
                sam_started = time.perf_counter()
                try:
                    self.input_logits = self._segment(self.inference_input)
                except Exception as exc:
                    self.input_error = str(exc)
                    raise
                finally:
                    report["input_sam_seconds"] = time.perf_counter()-sam_started
            if self.input_error:
                raise ValueError(self.input_error)
            sam_started = time.perf_counter()
            try:
                output_logits = self._segment(generated)
            finally:
                report["output_sam_seconds"] = time.perf_counter()-sam_started
            cut = math.log(self.policy.sam_threshold/(1-self.policy.sam_threshold))
            input_mask = (self.input_logits >= cut) & self.replacement
            output_mask = (output_logits >= cut) & self.replacement
            union = input_mask | output_mask
            radius = int(self.policy.glyph_guard)
            if radius:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1,)*2)
                union = cv2.dilate(union.astype(np.uint8), kernel) > 0
            union &= self.replacement
            glyph = union
            non_glyph = ~union
            for name, logits in (("input_probability", self.input_logits), ("output_probability", output_logits)):
                probabilities = 1/(1+np.exp(-np.clip(logits, -80, 80)))
                probabilities[~self.replacement] = 0
                images[name] = Image.fromarray(np.rint(probabilities*255).astype(np.uint8))
            for name, mask in (("input_glyph", input_mask), ("output_glyph", output_mask),
                               ("guarded_glyph", glyph), ("non_glyph", non_glyph)):
                images[name] = Image.fromarray(mask.astype(np.uint8)*255)
            overlay = np.asarray(self.reference).copy()
            overlay[glyph] = np.rint(.55*overlay[glyph]+.45*np.array([255, 40, 150])).astype(np.uint8)
            images["glyph_overlay"] = Image.fromarray(overlay)
            report.update(input_glyph_pixels=int(input_mask.sum()), output_glyph_pixels=int(output_mask.sum()),
                          glyph_pixels=int(glyph.sum()))
            if not glyph.any():
                raise ValueError("Empty combined glyph mask in replacement area")
            report["pixels_before"] = pixel_metrics(self.reference, generated, non_glyph, self.quality)
            correction_started = time.perf_counter()
            try:
                corrected, fallbacks = project_non_glyph(self.reference, generated, non_glyph, self.quality)
                images["non_glyph_corrected"] = Image.fromarray(corrected)
                reconstructed, iterations = harmonic_background(corrected, glyph, non_glyph, self.cancel_check)
                reconstructed[~self.replacement] = np.asarray(generated)[~self.replacement]
            finally:
                report["correction_seconds"] = time.perf_counter()-correction_started
            image = Image.fromarray(reconstructed)
            images["reconstructed"] = image
            report.update(status="applied", pixels_after=pixel_metrics(self.reference, image, non_glyph & self.replacement, self.quality),
                          fallback_pixels=fallbacks, harmonic_iterations=iterations)
            for stage, output in (("before", generated), ("after", image)):
                l, ab = pixel_differences(self.reference, output)
                images["brightness_"+stage] = heatmap(l, self.quality.brightness_limit)
                images["color_"+stage] = heatmap(ab, self.quality.color_limit)
            return image, report, images
        except Exception as exc:
            report["reason"] = f"{type(exc).__name__}: {exc}"
            return None, report, images
        finally:
            report["total_seconds"] = time.perf_counter()-started
