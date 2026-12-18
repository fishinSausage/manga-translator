"""Mode 11: frozen v6 outline refinement, applied after upscaled Klein inference.

The pure rules come from the 26-page offline experiment. They only expand the
paste mask, before background matching; SAM and Klein inputs stay mode 10's.
"""
import time
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label as component_labels
from PIL import Image
from core.image.klein_glyph_adaptive import AdaptiveGlyphKleinInpainter

OUTLINE_POLICY = "confirmed_bands_v6"
MAX_BAND = 20
OUTPUT_MATCH_RADIUS = 3
CHANGE_DISTANCE = 28.
GUARD = 2


def raw_difference(reference,generated,eligible,radius=OUTPUT_MATCH_RADIUS):
    """Minimum RGB difference over a small neighborhood, tolerating local drift."""
    ys,xs=np.where(eligible);ref=reference[ys,xs].astype(np.int16)
    best=np.full(len(xs),np.inf,np.float32)
    h,w=eligible.shape
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx*dx+dy*dy>radius*radius:
                continue
            ry=np.clip(ys+dy,0,h-1);rx=np.clip(xs+dx,0,w-1)
            delta=generated[ry,rx].astype(np.float32)-ref
            best=np.minimum(best,np.sqrt(np.sum(delta*delta,axis=1)))
    result=np.zeros(eligible.shape,np.float32);result[ys,xs]=best
    return result

def confirmed_bands(reference,generated,seed,baseline,domain):
    """Source-color candidates plus output evidence; no blanket fixed halo."""
    ref=np.asarray(reference);seed=np.asarray(seed,bool)&domain
    if not seed.any():
        return baseline.copy(),dict(added_pixels=0,components=0,reason='empty seed')
    distance,nearest=distance_transform_edt(~seed,return_indices=True)
    count,labels,stats,_=cv2.connectedComponentsWithStats(seed.astype(np.uint8),connectivity=8)
    owner=labels[nearest[0],nearest[1]]
    pale=(ref.min(axis=2)>=200)&(np.ptp(ref.astype(np.int16),axis=2)<=60)
    hsv=cv2.cvtColor(ref,cv2.COLOR_RGB2HSV)
    chromatic=np.zeros_like(seed)
    ink_palettes=[]
    removed_components=[]
    core_checks=[]
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]<8:
            continue
        sy,sx=np.where(labels==label)
        colors=ref[sy,sx]
        quantized=(colors.astype(np.int32)//16)
        keys=quantized[:,0]*256+quantized[:,1]*16+quantized[:,2]
        values,counts=np.unique(keys,return_counts=True)
        prototype=np.median(colors[keys==values[counts.argmax()]],axis=0)
        core_points=np.linalg.norm(colors.astype(float)-prototype,axis=1)<=35
        core=np.zeros_like(seed);core[sy[core_points],sx[core_points]]=True
        core_delta=raw_difference(ref,generated,core,radius=1)
        removed_fraction=float((core_delta[core]>=28).mean()) if core.any() else 0.
        core_checks.append(dict(component=int(label),removed_ink_fraction=round(removed_fraction,3)))
        if removed_fraction<.65:
            continue
        removed_components.append(label)
        ink=hsv[sy,sx]
        saturated=ink[:,1]>=70
        if saturated.sum()<max(8,len(ink)*.4):
            continue
        hues=ink[saturated,0].astype(int)
        hist=np.bincount(hues,minlength=180)
        hue=int(hist.argmax())
        hue_delta=np.minimum(abs(hues-hue),180-abs(hues-hue))
        if (hue_delta<=10).mean()<.6:
            continue
        nearby=(owner==label)&(distance<=MAX_BAND)
        diff=np.abs(hsv[:,:,0].astype(int)-hue);diff=np.minimum(diff,180-diff)
        chromatic |= nearby&(diff<=12)&(hsv[:,:,1]>=30)&(hsv[:,:,2]>=90)
        ink_palettes.append(dict(component=int(label),hue=hue))
    # Small, faint furigana can have the same gray as reconstructed hair.
    # A nearby, clearly erased larger glyph may support its outline, while an
    # isolated group whose ink is retained receives no expansion.
    initial_removed=set(removed_components)
    confirmed_set=set(removed_components)
    for _ in range(3):
        if not confirmed_set:break
        trusted_seed=np.isin(labels,list(confirmed_set))
        near_trusted=cv2.dilate(trusted_seed.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))>0
        accepted=[]
        for current in range(1,count):
            if current in confirmed_set:continue
            ys,xs=np.where(labels==current)
            if not near_trusted[ys,xs].any():continue
            nearby_labels=np.unique(owner[np.clip(ys[:,None]+np.arange(-6,7),0,seed.shape[0]-1),xs[:,None]])
            trusted_areas=[stats[k,cv2.CC_STAT_AREA] for k in confirmed_set if k in nearby_labels]
            typical=float(np.median(trusted_areas)) if trusted_areas else float(np.median(stats[list(initial_removed),cv2.CC_STAT_AREA]))
            if stats[current,cv2.CC_STAT_AREA]<=max(96,typical*.6):accepted.append(current)
        if not accepted:break
        confirmed_set.update(accepted)
    removed_components=sorted(confirmed_set)
    # Assign the closest confidently erased ink palette across small glyph
    # components too, so faint colored furigana/rims are not treated as gray.
    if ink_palettes:
        colored_seed=np.isin(labels,[p['component'] for p in ink_palettes])
        color_dist,color_nearest=distance_transform_edt(~colored_seed,return_indices=True)
        palette_by_label=np.zeros(count,np.int16)
        for p in ink_palettes:palette_by_label[p['component']]=p['hue']
        hue_map=palette_by_label[labels[color_nearest[0],color_nearest[1]]]
        diff=np.abs(hsv[:,:,0].astype(int)-hue_map);diff=np.minimum(diff,180-diff)
        chromatic |= (color_dist<=MAX_BAND)&(diff<=12)&(hsv[:,:,1]>=30)&(hsv[:,:,2]>=90)
    support=(distance<=MAX_BAND)&domain&np.isin(owner,removed_components)
    eligible=support&(pale|chromatic)&~baseline
    delta=raw_difference(ref,generated,eligible)
    confirmed=eligible&((delta>=CHANGE_DISTANCE)|(chromatic&(delta>=14)))
    # Require a candidate color band to join the existing glyph boundary.
    connected_color=(pale|chromatic)&support
    cc,n=component_labels(connected_color)
    touches=cv2.dilate(baseline.astype(np.uint8),np.ones((3,3),np.uint8))>0
    ids=np.unique(cc[touches&connected_color]);ids=ids[ids>0]
    joined=np.isin(cc,ids)
    confirmed &= joined
    grown=cv2.dilate(confirmed.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*GUARD+1,)*2))>0
    # Anti-aliased rim pixels need less contrast; stable exterior pixels do not.
    fringe=grown&~confirmed&~baseline&domain
    fringe_delta=raw_difference(ref,generated,fringe)
    grown=confirmed|(fringe&(fringe_delta>=14))
    candidate=(baseline|grown)&domain
    holes=binary_fill_holes(candidate)&~candidate&domain&np.isin(owner,removed_components)
    hole_delta=raw_difference(ref,generated,holes)
    filled=holes&(pale|chromatic)&(hole_delta>=14)
    candidate |= filled
    return candidate,dict(added_pixels=int((candidate&~baseline).sum()),
        confirmed_pale_pixels=int((confirmed&pale).sum()),confirmed_colored_pixels=int((confirmed&chromatic).sum()),
        enclosed_gap_pixels=int(filled.sum()),components=count-1,ink_palettes=ink_palettes,
        components_confirmed_removed=len(initial_removed),neighbor_supported_components=sorted(confirmed_set-initial_removed),core_checks=core_checks)


def outline_domain(replacement, bbox, panel_bbox=None, context_panels=None, protection=None):
    """Bound outline growth to native context, assigned panel and balloon guard."""
    plan = np.asarray(replacement, bool)
    domain = plan.copy()
    bx, by, ex, ey = bbox
    height, width = plan.shape

    def local_bounds(panel, inset=0):
        px0, py0, px1, py1 = panel
        x0 = max(0, min(width, int(np.ceil(px0 + inset - bx))))
        y0 = max(0, min(height, int(np.ceil(py0 + inset - by))))
        x1 = max(0, min(width, int(np.floor(px1 - inset - bx))))
        y1 = max(0, min(height, int(np.floor(py1 - inset - by))))
        return x0, y0, x1, y1

    if panel_bbox is not None:
        x0, y0, x1, y1 = local_bounds(panel_bbox, 1)
        if x1 > x0 and y1 > y0:
            domain[y0:y1, x0:x1] = True
    else:
        domain[:] = True
        for panel in context_panels or ():
            x0, y0, x1, y1 = local_bounds(panel)
            if x1 > x0 and y1 > y0:
                domain[y0:y1, x0:x1] = False
        domain |= plan
    if protection is not None:
        domain &= ~np.asarray(protection, bool)
    return domain


class OutlineGlyphKleinInpainter(AdaptiveGlyphKleinInpainter):
    uses_outline_heuristic = True

    def _refine_glyph_mask(self, reference, generated, glyph, replacement, protection,
                           bbox, context, images, report):
        started = time.perf_counter()
        seed = np.asarray(images["input_glyph"].convert("L")) > 0
        domain = outline_domain(replacement, bbox, context.get("context_panel_bbox"),
                                 context.get("context_panels"), protection)
        refined, detail = confirmed_bands(reference, generated, seed, glyph, domain)
        detail.update(policy=OUTLINE_POLICY, baseline_pixels=int(glyph.sum()),
                      refined_pixels=int(refined.sum()), max_band_distance_px=MAX_BAND,
                      output_neighborhood_radius_px=OUTPUT_MATCH_RADIUS,
                      change_rgb_distance=CHANGE_DISTANCE, antialias_guard_px=GUARD,
                      outside_text_plan_pixels=int((refined & ~replacement).sum()))
        report["outline"] = detail
        report["glyph_pixels"] = int(refined.sum())
        images["baseline_mask"] = Image.fromarray(glyph.astype(np.uint8) * 255)
        images["outline_added_mask"] = Image.fromarray((refined & ~glyph).astype(np.uint8) * 255)
        images["outline_domain"] = Image.fromarray(domain.astype(np.uint8) * 255)
        images["glyph_mask"] = Image.fromarray(refined.astype(np.uint8) * 255)
        report["correction_seconds"] += time.perf_counter() - started
        return refined
