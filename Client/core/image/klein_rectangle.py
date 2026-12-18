"""Mode 10: Mode 9's context and correction with complete text-region masks."""
import numpy as np
from PIL import Image

from core.image.klein_glyph_adaptive import AdaptiveGlyphKleinInpainter


POLICY = "rectangle_background_v1"


class RectangleKleinInpainter(AdaptiveGlyphKleinInpainter):
    uses_adaptive_glyph_mask = False
    mask_event = "klein_rectangle"

    def _replacement_data(self, crop, inference, replacement, detection):
        # No SAM inference or glyph classification: every planned region pixel
        # is eligible for replacement. The surrounding panel remains context.
        mask = np.asarray(replacement, bool).copy()
        clean = np.zeros_like(mask)
        detail = dict(category="rectangle", mask_pixels=int(mask.sum()))
        report = dict(status="applied", policy=POLICY, mask_pixels=int(mask.sum()),
                      sam_seconds=0., correction_seconds=0., adaptive=detail,
                      background_matching_enabled=self.luminance_correction)
        images = dict(reference=crop, replacement_mask=Image.fromarray(mask.astype(np.uint8) * 255))
        # Full-region correction uses the same local boundary color field as
        # Mode 9's artwork branch, without glyph-derived white/dark sampling.
        return mask, None, clean, detail, report, images
