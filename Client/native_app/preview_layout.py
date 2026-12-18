"""Native preview presentation rules, including saved workspaces."""
import re

HIDDEN_STAGES = frozenset((
    "input", "bubble_candidates", "bubble_deduplicated", "bubble_routing",
    "bubble_verified", "bubble_masks", "panels", "speech_edges",
    "outside_candidates", "outside_nested", "outside_filtered", "outside_split",
    "outside_bounds", "panel_order", "assignment", "reading_order", "crops",
    "inpaint_paddings"))


def preview_entry(key, entry):
    if key in HIDDEN_STAGES:
        return None
    entry = dict(entry)
    if key == "filter-overview":
        entry["order"] = (0, 0, 0)
    elif key == "detection-overview":
        entry["order"] = (1, 0, 0)
    elif key == "inpainting-overview":
        entry["order"] = (2, 0, 0)
    elif key == "inpaint_masks":
        entry.update(title="Planned inpainting masks · saved run", order=(2, 0, 0),
                     note="This older preview contains planned masks. Actual model-crop coordinates were not saved.")
    if key.startswith(("call-", "detail-")):
        match = re.match(r"call-(\d+)-", key)
        entry.update(presentation="compact", group=f"call-{match[1]}" if match else "saved-inpainting")
    return entry
