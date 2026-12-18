"""Region choices for the shared OSB cleanup path; no separate inference engine."""
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Optional

import numpy as np


SMALL_OVERRUN_PANEL_POLICY = "panel_small_overrun_v4"


class CleanupCancelled(BaseException):
    """Cooperative cancellation escapes legacy cleanup fallback handlers."""


@dataclass
class CleanupOptions:
    regions: str = "standard"
    detections: Optional[list] = None
    translation_data: bool = True
    strict: bool = False
    cancel_check: Optional[Callable[[], None]] = None
    inpainter: Any = None
    rectangle_expansion: Optional[float] = None
    panel_aware_regions: bool = False
    clip_small_panel_overruns: bool = False

    def check_cancel(self):
        if self.cancel_check:
            self.cancel_check()


def panel_boxes(panels, width, height):
    """Canonical native-coordinate, half-open panel bounds."""
    boxes = set()
    for panel in panels or []:
        x0, y0, x1, y1 = [float(v) for v in panel]
        box = (max(0, int(np.floor(x0))), max(0, int(np.floor(y0))),
               min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1))))
        if box[2] > box[0] and box[3] > box[1]:
            boxes.add(box)
    return sorted(boxes)


def containing_panel(box, panels):
    matches = [p for p in panels if p[0] <= box[0] and p[1] <= box[1]
               and p[2] >= box[2] and p[3] >= box[3]]
    return min(matches, key=lambda p: ((p[2]-p[0])*(p[3]-p[1]), p)) if matches else None


def boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def intersecting_panel(box, panels):
    """Use the panel containing the largest portion of crossing text."""
    matches = [p for p in panels if boxes_overlap(box, p)]
    def rank(p):
        overlap = (min(box[2],p[2])-max(box[0],p[0])) * (min(box[3],p[3])-max(box[1],p[1]))
        return (-overlap, (p[2]-p[0])*(p[3]-p[1]), p)
    return min(matches, key=rank) if matches else None


def small_panel_overrun(box, panel):
    """Allow detector jitter of 2% per panel axis (2–8px), with 95% inside."""
    x0, y0, x1, y1 = box
    px0, py0, px1, py1 = panel
    tolerance_x = max(2, min(8, int(np.ceil((px1-px0)*.02))))
    tolerance_y = max(2, min(8, int(np.ceil((py1-py0)*.02))))
    if (px0-x0 > tolerance_x or x1-px1 > tolerance_x
            or py0-y0 > tolerance_y or y1-py1 > tolerance_y):
        return False
    area = (x1-x0)*(y1-y0)
    inside = max(0, min(x1,px1)-max(x0,px0)) * max(0, min(y1,py1)-max(y0,py0))
    return area > 0 and inside >= .95*area


def panel_context_crop(box, width, height, padding, panels, owner=None, *, clip_small_overruns=False,
                       text_boxes=None):
    """Full panel for inside text, panel/text union for crossing, bounded outside padding."""
    x0, y0, x1, y1 = box
    desired = (max(0, x0-padding), max(0, y0-padding),
               min(width, x1+padding), min(height, y1+padding))
    panels = panel_boxes(panels, width, height)
    owner = owner or containing_panel(box, panels) or intersecting_panel(box, panels)
    if owner is not None:
        if not boxes_overlap(box, owner):
            raise ValueError("Context panel must overlap the replacement box")
        candidates = [box] if text_boxes is None else text_boxes
        if clip_small_overruns and candidates and all(small_panel_overrun(b, owner) for b in candidates):
            return owner
        return (max(0,min(x0,owner[0])), max(0,min(y0,owner[1])),
                min(width,max(x1,owner[2])), min(height,max(y1,owner[3])))
    # New panels in padding remain obstacles; touching edges are allowed.
    blockers = [p for p in panels if boxes_overlap(p, desired) and not boxes_overlap(p, box)]
    edges = [{desired[0]}, {desired[1]}, {desired[2]}, {desired[3]}]
    for px0, py0, px1, py1 in blockers:
        if desired[0] < px1 <= x0: edges[0].add(px1)
        if desired[1] < py1 <= y0: edges[1].add(py1)
        if x1 <= px0 < desired[2]: edges[2].add(px0)
        if y1 <= py0 < desired[3]: edges[3].add(py0)
    def rank(crop):
        left, top, right, bottom = crop
        area = (right-left)*(bottom-top)
        imbalance = abs((x0-left)-(right-x1)) + abs((y0-top)-(bottom-y1))
        return (-area, imbalance, crop)
    return min((crop for crop in product(*edges)
                if not any(boxes_overlap(crop, p) for p in blockers)), key=rank)


def rectangle_groups(results, width, height, merge=False, expansion=0.0, panels=None):
    """Use panel batches with individual masks, or legacy merged rectangles without panels."""
    boxes = []
    owners = []
    bounds = panel_boxes(panels, width, height)
    for index, (box, confidence) in enumerate(results):
        x0, y0, x1, y1 = [float(v) for v in box]
        x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        x1, y1 = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
        if x1 > x0 and y1 > y0:
            boxes.append((index, (x0, y0, x1, y1), float(confidence)))
            owners.append(containing_panel((x0, y0, x1, y1), bounds))
    components = []
    context_owners = {}
    if panels is not None:
        available = set(range(len(boxes)))
        # Crossing calls go first and consume the inside masks of their panel.
        # Original boxes stay individual masks; no enclosing rectangle is filled.
        for i, (_,box,_) in enumerate(boxes):
            if owners[i] is not None:
                continue
            panel = intersecting_panel(box,bounds)
            if panel is None:
                continue
            inside = [j for j in sorted(available) if owners[j] == panel]
            component = [i] + inside
            components.append(component)
            context_owners[i] = panel
            available.difference_update(component)
        for i in sorted(available):
            if i not in available:
                continue
            panel = owners[i]
            component = [j for j in sorted(available) if owners[j] == panel] if panel else [i]
            components.append(component)
            context_owners[i] = panel
            available.difference_update(component)
    remaining = list(range(len(boxes)))
    if panels is not None:
        remaining = []
    while remaining:
        component = [remaining.pop(0)]
        if merge:
            cursor = 0
            while cursor < len(component):
                a = boxes[component[cursor]][1]
                for candidate in remaining[:]:
                    b = boxes[candidate][1]
                    if boxes_overlap(a, b):
                        component.append(candidate)
                        remaining.remove(candidate)
                cursor += 1
        components.append(component)
    groups = []
    for component in components:
        members = [boxes[i] for i in component]
        x0 = min(row[1][0] for row in members)
        y0 = min(row[1][1] for row in members)
        x1 = max(row[1][2] for row in members)
        y1 = max(row[1][3] for row in members)
        original = dict(x=x0, y=y0, width=x1-x0, height=y1-y0)
        dx, dy = (x1-x0)*expansion, (y1-y0)*expansion
        x0, y0 = max(0, int(np.floor(x0-dx))), max(0, int(np.floor(y0-dy)))
        x1, y1 = min(width, int(np.ceil(x1+dx))), min(height, int(np.ceil(y1+dy)))
        mask = np.zeros((height, width), bool)
        individual_masks = []
        if panels is not None:
            for _, (mx0,my0,mx1,my1), _ in members:
                member_mask = np.zeros_like(mask)
                mdx,mdy = (mx1-mx0)*expansion,(my1-my0)*expansion
                member_mask[max(0,int(np.floor(my0-mdy))):min(height,int(np.ceil(my1+mdy))),
                            max(0,int(np.floor(mx0-mdx))):min(width,int(np.ceil(mx1+mdx)))] = True
                individual_masks.append(member_mask)
                mask |= member_mask
        else:
            mask[y0:y1, x0:x1] = True
            individual_masks = [mask]
        groups.append(dict(combined_mask=mask, individual_masks=individual_masks,
                           bbox=dict(x=x0, y=y0, width=x1-x0, height=y1-y0),
                           original_bbox=original, mask_indices=[row[0] for row in members],
                           confidence=sum(row[2] for row in members)/len(members)))
        if panels is not None:
            groups[-1]["panel_bbox"] = context_owners[component[0]]
    return groups
