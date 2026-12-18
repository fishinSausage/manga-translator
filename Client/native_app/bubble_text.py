"""Enlarge the existing lettering inside speech bubbles; no OCR, translation or models.

A bubble is a bright connected region that is reasonably
convex, and encloses only small dark marks (the glyphs and their furigana). The
marks are cut out with their anti-aliasing, erased, scaled as one block so the
layout stays intact, and pasted back as large as the bubble interior allows.
Outlined dark bubbles can also hold light lettering.

Optionally, lettering edged in white on screentone, a gradient or black (tinted
bubbles, caption boxes, narration over the art) grows over the smooth tone round it;
its old spot is filled with tone copied from beside it.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Pixels at least this bright can belong to a bubble interior.
WHITE_LEVEL = 200
# Pixels this dark count as lettering inside a bubble.
INK_LEVEL = 150


@dataclass(frozen=True)
class Bubble:
    x: int
    y: int
    width: int
    height: int
    scale: float


def read_image(path):
    """Decode with NumPy so Unicode Windows paths work."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {Path(path).name}")
    return image


def write_png(path, image):
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Could not encode the PNG image.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(str(path))


def _disk(radius):
    size = 2 * max(1, int(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _fill_holes(mask):
    """mask (uint8 0/1) with every enclosed hole filled."""
    # A one-pixel frame of background lets one flood fill reach all of the outside.
    background = np.pad(1 - mask, 1, constant_values=1)
    cv2.floodFill(background, None, (0, 0), 2)
    return (background[1:-1, 1:-1] != 2).astype(np.uint8)


def _fits(ink, safe, scale, center):
    """Whether ink scaled by scale and centered at center lies inside safe."""
    height, width = ink.shape
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = round(center[0] - new_w / 2), round(center[1] - new_h / 2)
    if left < 0 or top < 0 or left + new_w > safe.shape[1] or top + new_h > safe.shape[0]:
        return False
    scaled = cv2.resize(ink, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return not np.any(scaled > safe[top:top + new_h, left:left + new_w])


def _largest_scale(ink, safe, center, limit):
    if not _fits(ink, safe, 1., center):
        return 1.
    if _fits(ink, safe, limit, center):
        return limit
    low, high = 1., limit
    for _ in range(9):
        middle = (low + high) / 2
        if _fits(ink, safe, middle, center):
            low = middle
        else:
            high = middle
    return low


def _runs(profile):
    """(start, end) of every run of nonzero entries."""
    on = np.concatenate(([0], (np.asarray(profile) > 0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(on))
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def _text_lines(holes, horizontal=False):
    """Lines of words [(top, bottom, [(left, right), ...]), ...] for horizontal lettering,
    or None for vertical writing, which keeps its layout and is only scaled as a block."""
    columns = _runs(holes.sum(axis=0))
    tall = total = 0
    for left, right in columns:
        rows = np.flatnonzero(holes[:, left:right].any(axis=1))
        weight = int(holes[:, left:right].sum())
        total += weight
        # Vertical writing splits into tall, narrow columns of characters set close; a
        # horizontal line never does, nor do blocks of lines far apart in two lobes.
        gaps = np.flatnonzero(np.diff(rows) > right - left)
        stretches = np.concatenate((rows[gaps], [rows[-1]])) - np.concatenate(([rows[0]], rows[gaps + 1]))
        if stretches.max() + 1 >= 2 * (right - left):
            tall += weight
    if not columns or not horizontal and tall * 2 > total:
        return None
    rows = _runs(holes.sum(axis=1))
    typical = float(np.median([bottom - top for top, bottom in rows]))
    merged = []
    for top, bottom in rows:
        # A detached dot or accent joins the line it belongs to.
        if merged and (bottom - top < typical * .4 or merged[-1][1] - merged[-1][0] < typical * .4) \
                and top - merged[-1][1] < typical * .5:
            merged[-1] = (merged[-1][0], bottom)
        else:
            merged.append((top, bottom))
    kept = []
    for number, (top, bottom) in enumerate(merged):
        # A speck is no line, nor is a short mark a whole line away from the text;
        # left in place, it is erased with the lettering.
        gaps = [top - merged[number - 1][1]] if number else []
        if number + 1 < len(merged):
            gaps.append(merged[number + 1][0] - bottom)
        gap = min(gaps, default=0)
        if len(merged) > 1 and (bottom - top < typical * .4 or bottom - top < typical * .6 and gap > typical):
            continue
        runs = []
        for left, right in _runs(holes[top:bottom].sum(axis=0)):
            ink = np.flatnonzero(holes[top:bottom, left:right].any(axis=1))
            runs.append((left, right, ink[-1] - ink[0] + 1 >= (bottom - top) * .5))
        kept.append((top, bottom, runs))
    # Lettering spaces words a fifth of a line apart at least, while letters sit closer;
    # a font whose letters nearly touch may space words closer still. A dot or comma
    # may stand further off its own word, as in "HUH...?". A gap a pixel wider than the
    # usual one between letters is still one, as in small lettering whose letters stand
    # 2 or 3 pixels apart, a fifth of its 14-pixel line.
    close = [after[0] - before[1] for top, bottom, runs in kept for before, after in zip(runs, runs[1:])
             if before[2] and after[2] and after[0] - before[1] <= (bottom - top) * .15]
    letter_gap = float(np.median(close)) if len(close) >= 3 else np.inf
    within = letter_gap + 1 if len(close) >= 3 else 0
    lines = []
    for top, bottom, runs in kept:
        height, words, after_letter = bottom - top, [], False
        for left, right, letter in runs:
            space = max(2, within, min(height * .2, letter_gap * 2.5 + 1)) if letter and after_letter else max(2, height * .3)
            if words and left - words[-1][1] <= space:
                words[-1] = (words[-1][0], right)
            else:
                words.append((left, right))
            after_letter = letter
        lines.append((top, bottom, words))
    if not lines:
        return None
    # Spaced words are wider than tall; cutting vertical writing into rows yields
    # single square characters instead (furigana can hide its column gaps).
    if np.median([(right - left) / (bottom - top) for top, bottom, words in lines
                  for left, right in words]) < 1.3:
        return None
    # A lone letter split off by a gap short of a clear word space, as a kerned
    # italic L from its Y, stays with its neighbour: a one-letter word stands a full
    # space off, and words joined wrongly only wrap together.
    for top, bottom, words in lines:
        height = bottom - top
        for number in range(len(words) - 1, -1, -1):
            left, right = words[number]
            if len(words) < 2 or right - left > height * .8:
                continue
            before = left - words[number - 1][1] if number else np.inf
            after = words[number + 1][0] - right if number + 1 < len(words) else np.inf
            if min(before, after) < height * .3:
                other = number - 1 if before <= after else number + 1
                words[min(number, other)] = (min(left, words[other][0]), max(right, words[other][1]))
                del words[max(number, other)]
    return lines


def _safe_rows(safe):
    """Per row of safe, the longest run of safe pixels as (left, right); (0, 0) when none."""
    extents = np.zeros((safe.shape[0], 2), np.int32)
    for row in np.flatnonzero(safe.any(axis=1)):
        runs = _runs(safe[row])
        extents[row] = max(runs, key=lambda run: run[1] - run[0])
    return extents


def _wrap(lines, extents, scale):
    """Places every word at scale in the bubble, wrapped and centered line by line;
    returns [(word, x, y)] with word = (line, left, right), or None if they do not fit."""
    heights = [bottom - top for top, bottom, _ in lines]
    height = max(heights) * scale
    gaps = [lines[k + 1][0] - lines[k][1] for k in range(len(lines) - 1)]
    pitch = height + max(1., (float(np.median(gaps)) if gaps else max(heights) * .3)) * scale
    spaces = [words[k + 1][0] - words[k][1] for _, _, words in lines for k in range(len(words) - 1)]
    space = (float(np.median(spaces)) if spaces else max(heights) * .4) * scale
    words = [(number, left, right) for number, (_, _, line_words) in enumerate(lines) for left, right in line_words]
    usable = np.flatnonzero(extents[:, 1] > extents[:, 0])
    if not len(usable):
        return None
    first, last = int(usable[0]), int(usable[-1]) + 1
    middle = (first + last) / 2
    for count in range(1, len(words) + 1):
        block = (count - 1) * pitch + height
        if block > last - first:
            return None
        placed, index = [], 0
        for row in range(count):
            top = round(middle - block / 2 + row * pitch)
            band = extents[top:top + int(np.ceil(height))]
            left, right = int(band[:, 0].max()), int(band[:, 1].min())
            chosen, width = [], 0.
            while index < len(words):
                word_width = (words[index][2] - words[index][1]) * scale
                needed = word_width + (width + space if chosen else 0.)
                if needed > right - left:
                    break
                chosen.append((words[index], width + (space if chosen else 0.)))
                width, index = needed, index + 1
            if not chosen:
                break   # an empty line inside the text would read as a break
            start = left + (right - left - width) / 2
            placed.extend((word, start + offset, top) for word, offset in chosen)
        if index == len(words):
            return placed
    return None


def _reflowed(lines, safe, limit):
    """Largest scale up to limit at which the words re-wrap inside safe, with its layout."""
    extents = _safe_rows(safe)
    if _wrap(lines, extents, 1.) is None:
        return 1., None
    best = limit if _wrap(lines, extents, limit) is not None else None
    if best is None:
        low, high = 1., limit
        for _ in range(9):
            middle = (low + high) / 2
            if _wrap(lines, extents, middle) is not None:
                low = middle
            else:
                high = middle
        best = low
    return best, _wrap(lines, extents, best)


def _text_blocks(lines):
    """Separate passages in joined balloons by vertical or clear sideways gaps."""
    blocks, start = [], 0
    for number in range(1, len(lines) + 1):
        sideways = False
        if number < len(lines):
            previous, following = lines[number - 1], lines[number]
            previous_left = min(left for left, _ in previous[2])
            previous_right = max(right for _, right in previous[2])
            following_left = min(left for left, _ in following[2])
            following_right = max(right for _, right in following[2])
            gap = max(following_left - previous_right, previous_left - following_right)
            height = max(previous[1] - previous[0], following[1] - following[0])
            sideways = (number >= 3 and len(lines) - number >= 3 and gap > height and
                        abs((previous_left + previous_right) -
                             (following_left + following_right)) > 4 * height)
        if number == len(lines) or sideways or lines[number][0] - lines[number - 1][1] > lines[number - 1][1] - lines[number - 1][0]:
            blocks.append((start, number))
            start = number
    return blocks


def _block_parts(lines, filled, blocks):
    """Separate joined lobes at the waist between their passages, rather than at
    the midpoint between old text positions that may themselves be off center."""
    cuts = [0]
    for (_, stop), (start, _) in zip(blocks, blocks[1:]):
        top, bottom = lines[stop - 1][1], lines[start][0]
        widths = filled[top:bottom].sum(axis=1)
        middle = (top + bottom) // 2
        necks = np.flatnonzero(widths == widths.min()) + top
        neck = int(necks[np.argmin(np.abs(necks - middle))])
        margin = min(lines[stop - 1][1] - lines[stop - 1][0], lines[start][1] - lines[start][0])
        if top + margin < neck < bottom - margin and widths.min() < min(widths[0], widths[-1]) * .9:
            middle = neck
        cuts.append(middle)
    cuts.append(filled.shape[0])
    rows = np.arange(filled.shape[0])[:, None]
    return [np.broadcast_to((rows >= top) & (rows < bottom), filled.shape) for top, bottom in zip(cuts, cuts[1:])]


def _diagonal_passages(holes, filled):
    """Two diagonal balloons can have text on the same rows. Find their distinct
    bodies before reading lines, so words from different passages never mix."""
    # A solid rectangular caption has no separate lobes. OpenCV's distance
    # transform also has no background pixel to measure from in this case.
    if filled.all():
        return None
    distance = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
    _, first_radius, _, first = cv2.minMaxLoc(distance)
    remaining = distance.copy()
    cv2.circle(remaining, first, max(1, round(first_radius * 1.2)), 0, -1)
    _, second_radius, _, second = cv2.minMaxLoc(remaining)
    if (second_radius < max(15, first_radius * .45)
            or abs(first[0] - second[0]) < second_radius * .5):
        return None
    xs = np.linspace(first[0], second[0], 64).round().astype(int)
    ys = np.linspace(first[1], second[1], 64).round().astype(int)
    if distance[ys, xs].min() >= min(first_radius, second_radius) * .8:
        return None  # A single oval has no waist separating two bodies.
    rows, columns = np.ogrid[:filled.shape[0], :filled.shape[1]]
    labels = np.where((columns - first[0]) ** 2 + (rows - first[1]) ** 2 <=
                      (columns - second[0]) ** 2 + (rows - second[1]) ** 2, 1, 2).astype(np.uint8)
    count, marks, _, centers = cv2.connectedComponentsWithStats(holes, connectivity=8)
    owners = np.zeros(count, np.uint8)
    for index in range(1, count):
        cx, cy = np.rint(centers[index]).astype(int)
        owners[index] = labels[cy, cx]
    labels[holes > 0] = owners[marks[holes > 0]]  # Never split a letter at the waist.
    for top, bottom, words in _text_lines(holes) or ():
        for left, right in words:
            box = np.s_[top:bottom, left:right]
            if np.unique(labels[box][holes[box] > 0]).size > 1:
                return None  # A geometric split must never cut a word into two passages.
    spans = []
    for number in (1, 2):
        own = (holes & (labels == number)).astype(np.uint8)
        lines = _text_lines(own)
        if lines is None or len(lines) < 2 or sum(len(words) for _, _, words in lines) < 2:
            return None
        spans.append((lines[0][0], lines[-1][1]))
    if max(top for top, _ in spans) >= min(bottom for _, bottom in spans):
        return None  # Vertically separated passages already use _text_blocks.
    return labels


def _piece_passage(box, passages):
    top, bottom, left, right = box
    return int(passages[min(passages.shape[0] - 1, (top + bottom) // 2),
                        min(passages.shape[1] - 1, (left + right) // 2)])


def _outlined(gray, filled, x, y, fraction=.3):
    """Whether an outline runs round the bubble, rather than a glow's spikes with
    light between them or a soft edge."""
    h, w = filled.shape
    left, top = max(0, x - 3), max(0, y - 3)
    inside = np.zeros((min(gray.shape[0], y + h + 3) - top, min(gray.shape[1], x + w + 3) - left), np.uint8)
    inside[y - top:y - top + h, x - left:x - left + w] = filled
    ring = (cv2.dilate(inside, _disk(2)) > 0) & (inside == 0)
    return bool((ring & (gray[top:top + inside.shape[0], left:left + inside.shape[1]] < INK_LEVEL)).sum() > ring.sum() * fraction)


def _escaped_glyph(gray, filled, holes, x, y, glyph_height):
    """Whether lettering runs out across a soft, unoutlined bubble edge.

    Such a glyph is not enclosed, so moving the rest of the text would leave it
    behind. An outlined bubble keeps its lettering inside the outline, and a glow's
    spikes reaching in near the text run on outward, where a letter ends."""
    if _outlined(gray, filled, x, y):
        return False
    h, w = filled.shape
    pad = 3 + 2 * round(glyph_height)
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    inside = np.zeros((bottom - top, right - left), np.uint8)
    inside[y - top:y - top + h, x - left:x - left + w] = filled
    text = np.zeros_like(inside)
    text[y - top:y - top + h, x - left:x - left + w] = holes
    ring = (cv2.dilate(inside, _disk(2)) > 0) & (inside == 0)
    dark = (gray[top:bottom, left:right] < INK_LEVEL) & (inside == 0)
    near = ring & dark & (cv2.dilate(text, _disk(round(glyph_height))) > 0)
    if not near.any():
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    away = cv2.distanceTransform((inside == 0).astype(np.uint8), cv2.DIST_L2, 3)
    # A letter across the edge sticks out by its own height at most. Isolated
    # flecks at the tips of a glow's spikes are too small to be missing letters.
    return any(stats[label, cv2.CC_STAT_AREA] >= glyph_height
               and max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]) >= glyph_height * .6
               and away[labels == label].max() <= glyph_height + 2
               for label in np.unique(labels[near]))

def _clear_text_lines(holes, filled):
    """_text_lines read from the marks clear of the bubble's edge: spike tips or
    hatching that the paper happens to enclose there are drawing, not writing. Marks
    a pixel apart count as one, so a tangle of strokes goes as a whole. When such a
    tangle comes within a line of the text it may belong to it, and all marks count."""
    count, labels = cv2.connectedComponents(cv2.dilate(holes, np.ones((3, 3), np.uint8)), connectivity=8)
    edge = np.unique(labels[cv2.dilate(1 - filled, _disk(2)) > 0])
    edge = edge[edge > 0]
    if not len(edge):
        return _text_lines(holes)
    drawing = np.isin(labels, edge) & (holes > 0)
    lines = _text_lines(holes & ~drawing) if (holes & ~drawing).any() else None
    if lines is None:
        return _text_lines(holes)
    rows = np.flatnonzero(drawing.any(axis=1))
    for top, bottom, _ in lines:
        # Drawing just above or below a line may be part of its letters.
        height = bottom - top
        if np.any((rows >= top - height) & (rows < top) | (rows >= bottom) & (rows < bottom + height)):
            return _text_lines(holes)
    return lines


def _letters_on_paper(lines, holes, filled):
    """Whether paper surrounds every letter. Lettering drawn over art with a white
    outline encloses itself, but that outline ends a few pixels from its letters,
    where a bubble's paper goes on."""
    height = float(np.median([bottom - top for top, bottom, _ in lines]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    letters = np.flatnonzero(stats[:, cv2.CC_STAT_HEIGHT] >= height * .5)
    letters = letters[letters > 0]
    if not len(letters):
        return True
    kept = np.zeros(count, np.uint16)
    kept[letters] = letters
    near = cv2.dilate(kept[labels], _disk(max(2, round(height * .3))))
    around = (near > 0) & (holes == 0)
    total = np.bincount(near[around], minlength=count)[letters]
    off_paper = np.bincount(near[around & (filled == 0)], minlength=count)[letters]
    return bool(np.all(off_paper <= total * .35))


def _rescued_line_ends(lines, holes, filled, page, x, y, outlined=True):
    """A line may end close to the bubble's edge, but its last letter must not run
    into it: the bubble does not enclose such a letter, and moving the rest would
    leave it behind. A letter drawn over a panel border is lifted off and joins its
    word. page is the whole page in gray, (x, y) where the bubble's crop starts.
    Returns (holes, filled, lines, borders), borders being (rows, columns, row) of
    the page to redraw from the border's own pixels in that row; None when ink runs
    on into the edge and cannot be separated from it. Without an outline, ink thinner
    than letters meeting a line is a glow's spike reaching in."""
    h, w = holes.shape
    dark = page < WHITE_LEVEL
    extents = _safe_rows(filled)
    holes, filled, rescued, borders = holes.copy(), filled.copy(), [], []
    for top, bottom, words in lines:
        height = bottom - top
        words = list(words)
        line_marks = cv2.connectedComponents(holes[top:bottom].astype(np.uint8), connectivity=8)[0] - 1
        left_edge, right_edge = extents[(top + bottom) // 2]
        band = slice(y + max(0, top - 2), y + min(h, bottom + 2))
        above_row, below_row = max(0, y + top - 5), min(page.shape[0] - 1, y + bottom + 4)
        above, below = dark[above_row], dark[below_row]
        # A border runs on above and below the line; a letter stops within it, and
        # a bubble's curving outline runs on at least one way.
        border, continuing = above & below, above | below
        for at_end in (False, True):
            # Measured at the line's middle: an oval's curve nears a line's corners anyway.
            runs_out = (right_edge - words[-1][1] if at_end else words[0][0] - left_edge) < height * .5
            if not outlined and not runs_out:
                # The text ends clear of the glow's edge. Nearby hatching is not
                # another letter; _escaped_glyph already checks for real letters
                # beyond the paper before attempting this rescue.
                continue
            word_edge = x + (words[-1][1] if at_end else words[0][0] - 1)
            step = 1 if at_end else -1
            letter, runs, crossed, column = [], [], [], word_edge

            def spike(columns):
                # Faint tips of several spikes, or one stroke thinner than letters.
                ink = page[band][:, columns]
                rows = np.flatnonzero((ink < WHITE_LEVEL).any(axis=1))
                return not outlined and (ink.min() >= INK_LEVEL or rows[-1] - rows[0] + 1 < height * .6)

            def slanted():
                # An outline crossing the corner of a line of words aslant: in every column
                # one short run of ink, an edge of it moving on one way, the other edge too
                # until it meets other ink. A letter's strokes stand or lie flat, or meet;
                # three columns are no letter's slant yet. A line of a mark or two, such as
                # a mouth drawn on a cheek, is no line of words.
                if len(runs) < 3 or line_marks < 3:
                    return False
                spans = np.array(runs)
                if np.any(spans[:-1, 1] - spans[:-1, 0] >= max(5, height * .4)):
                    return False
                for edge in spans.T:
                    steps = np.diff(edge)
                    if (np.all(steps >= 0) or np.all(steps <= 0)) and abs(edge[-1] - edge[0]) >= len(runs) * .3:
                        return True
                return False
            while 0 <= column < page.shape[1]:
                inside = x <= column < x + w
                ink = dark[band, column]
                if inside:
                    ink = ink & (filled[band.start - y:band.stop - y, column - x] == 0)
                inked = bool(ink.any())
                if border[column]:
                    while 0 <= column < page.shape[1] and border[column] and len(crossed) < height * 2:
                        crossed.append(column)
                        column += step
                    break
                if inked and (continuing[column] or not inside):
                    if letter and not spike(letter) and not slanted():
                        return None   # the letter runs into an outline, or out of the bubble
                    letter = []
                    break
                if inked:
                    letter.append(column)
                    rows = np.flatnonzero(ink)
                    runs.append((rows[0], rows[-1]))
                elif letter or abs(column - word_edge) > max(2, height * .3):
                    break
                column += step
            if letter and not crossed:
                if len(letter) > height and spike(letter):
                    continue
                if runs_out and not slanted():
                    return None   # ink joined to the word runs into the edge: keep it as drawn
                continue
            if crossed:
                crossed = np.array(crossed)
                # Ink drawn over the border is darker than the border is elsewhere.
                overprint = page[band][:, crossed].astype(int) < np.minimum(
                    page[above_row, crossed], page[below_row, crossed]).astype(int) - 60
                if not letter:
                    if overprint.sum() >= height:
                        return None
                    continue
                letter = np.array(sorted(letter), int) - x
                if len(letter) > height * 1.5:
                    return None
                rows = slice(band.start - y, band.stop - y)
                glyph = np.zeros((h, w), bool)
                glyph[rows, letter] = dark[band][:, letter + x] & (filled[rows][:, letter] == 0)
                holes |= glyph.astype(np.uint8)
                filled |= glyph.astype(np.uint8)
                borders.append((band, crossed, above_row))
                words[-1 if at_end else 0] = ((words[-1][0], int(letter[-1]) + 1) if at_end
                                              else (int(letter[0]), words[0][1]))
        rescued.append((top, bottom, words))
    return holes, filled, rescued, borders


def _small_lettering(filled, holes):
    """Ink under a hundredth of a shape reads as small lettering in a large bubble when it
    is two marks or more, nearly all of it a quarter of the way in from the edge at least,
    and centred. A mark or two on a face or a sleeve sits near an outline or off to one side."""
    depth = cv2.distanceTransform(filled.astype(np.uint8), cv2.DIST_L2, 3)
    inner = (holes > 0) & (depth >= depth.max() * .25)
    if inner.sum() < (holes > 0).sum() * .95 or cv2.connectedComponents(inner.astype(np.uint8), connectivity=8)[0] < 3:
        return False
    h, w = filled.shape
    ys, xs = np.nonzero(inner)
    fy, fx = np.nonzero(filled)
    return np.hypot((ys.mean() - fy.mean()) / h, (xs.mean() - fx.mean()) / w) < .1


def _solidity(filled):
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = cv2.contourArea(cv2.convexHull(max(contours, key=cv2.contourArea)))
    return filled.sum() / hull_area if hull_area > 0 else 0.


def _caption_box(filled):
    """Rectangular and stepped caption boxes have straight, square-edged borders."""
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    corners = cv2.approxPolyDP(outline, max(2., min(filled.shape) * .02), True).reshape(-1, 2)
    if len(corners) < 4:
        return False
    across, down = np.abs(corners - np.roll(corners, 1, axis=0)).T
    length = np.hypot(across, down)
    axis_aligned = np.minimum(across, down) <= .12 * np.maximum(across, down)
    return length[axis_aligned].sum() >= .9 * length.sum()


def _caption_plans(image, x, y, region, filled, holes, max_scale, spill):
    """Fit intact caption passages, separating vertically staggered boxes at blank rows."""
    h, w = filled.shape
    cuts = [0]
    stepped = filled.mean() < .92
    if stepped:
        rows = _runs(holes.sum(axis=1))
        line_height = np.median([bottom - top for top, bottom in rows])
        gap = max(line_height * 1.5, min(w, h) * .1)
        cuts.extend((bottom + top) // 2 for (_, bottom), (top, _) in zip(rows, rows[1:])
                    if top - bottom >= gap)
    cuts.append(h)
    # The full width of a stepped box overstates the space available in each step.
    margin = 3 if len(cuts) > 2 else max(3, round(min(w, h) * .05))
    safe = cv2.erode(filled, _disk(margin), borderValue=0)
    paper = np.median(image[y:y + h, x:x + w][region > 0], axis=0).astype(np.uint8)

    plans = []
    for top, bottom in zip(cuts, cuts[1:]):
        own = holes[top:bottom]
        body = filled[top:bottom]
        room = safe[top:bottom].copy()
        if top:
            room[:margin] = 0
        if bottom < h:
            room[-margin:] = 0
        lettering = cv2.dilate(own, _disk(3)) & body
        scale, pieces = _layout(own, None, lettering, body, room, max_scale, 3)
        # Keep whole lines when spilling. A stepped box with inseparable passages
        # has no reliable per-passage boundary, so its layout must stay inside.
        lines = _text_lines(own, horizontal=True) if spill and (not stepped or len(cuts) > 2) else None
        may_spill = lines is not None and _upright_strokes(lines, own) >= 3
        if scale >= 1.05 or may_spill:
            glyph_height = np.median([end - start for start, end, _ in lines]) if may_spill else 0.
            plans.append(dict(x=x, y=y + top, filled=body, lettering=lettering, borders=[], paper=paper,
                              fit=(scale, pieces), spill=may_spill, glyph_height=glyph_height))
    return plans


def _bubble_pieces(region, x, y, minimum):
    """[(x, y, piece, core)] for a bright region that is not bubble-shaped: the pieces
    left once thin joins and a glow's spikes are cut off. core is the piece without
    spikes, where lettering may go."""
    region_filled = _fill_holes(region)
    # Without enclosed marks there is no lettering to find.
    if region_filled.sum() - region.sum() < region_filled.sum() * .01 or _solidity(region_filled) >= .8:
        return []
    radius = max(3, round(min(region.shape) * .04))
    # Cutting at a quarter of the size is as good for a hull and many times faster.
    step = max(1, radius // 4)
    small = cv2.resize(region, (-(-region.shape[1] // step), -(-region.shape[0] // step)),
                       interpolation=cv2.INTER_AREA) if step > 1 else region
    opened = cv2.morphologyEx(small, cv2.MORPH_OPEN, _disk(max(1, round(radius / step))))
    if step > 1:
        opened = cv2.resize(opened, (opened.shape[1] * step, opened.shape[0] * step),
                            interpolation=cv2.INTER_NEAREST)[:region.shape[0], :region.shape[1]] & region
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
    pieces = []
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < minimum:
            continue
        left, top, width, height = (int(value) for value in stats[index, :4])
        reach = radius + 1
        left, top, right, bottom = (max(0, left - reach), max(0, top - reach),
                                    min(region.shape[1], left + width + reach),
                                    min(region.shape[0], top + height + reach))
        # Cutting spikes off also eats into thin gaps between letters, so the piece
        # is the hull of what remains: glows and bubbles are convex.
        contours, _ = cv2.findContours((labels[top:bottom, left:right] == index).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        core = np.zeros((bottom - top, right - left), np.uint8)
        cv2.fillPoly(core, [cv2.convexHull(np.vstack(contours))], 1)
        core &= region_filled[top:bottom, left:right]
        grown = cv2.dilate(core, _disk(radius))
        # Lettering stays a hole exactly as in the whole region; the gaps between
        # spikes open to the outside there, so they are not holes of the piece.
        outside = region_filled[top:bottom, left:right] == 0
        piece = (region[top:bottom, left:right] | outside) & grown
        ys, xs = np.nonzero(grown)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        pieces.append((x + left + int(xs.min()), y + top + int(ys.min()), piece[box], core[box]))
    return pieces


def _runs_on(gray, filled, lines, x, y, white):
    """Whether lettering goes on past the first or last of lines, out of filled but in
    the white it was cut from: three marks of that line's letter height, touching that
    white, wholly within two lines' height beyond, as where closing a glow's gaps cut
    through its last line. A glow's spikes are long and thin or end in short clumps,
    an outline is longer than any letter. filled is at (x, y) of the page in gray;
    white is that white, of the whole page."""
    left = min(words[0][0] for _, _, words in lines) + x
    right = max(words[-1][1] for _, _, words in lines) + x
    for line_top, line_bottom, below in ((*lines[-1][:2], True), (*lines[0][:2], False)):
        size = line_bottom - line_top
        top, bottom = (y + line_bottom, y + line_bottom + size * 2) if below else (y + line_top - size * 2, y + line_top)
        top, bottom = max(0, top), min(gray.shape[0], bottom)
        if bottom <= top:
            continue
        ink = gray[top:bottom, left:right] < INK_LEVEL
        crop_top, crop_bottom = max(top, y), min(bottom, y + filled.shape[0])
        if crop_bottom > crop_top:
            ink[crop_top - top:crop_bottom - top] &= filled[crop_top - y:crop_bottom - y, left - x:right - x] == 0
        count, marks, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        touching = np.zeros(count, bool)
        touching[marks[cv2.dilate(white[top:bottom, left:right].astype(np.uint8), _disk(2)) > 0]] = True
        wide, tall, start = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_TOP]
        within = start + tall < bottom - top if below else start > 0
        letters = touching & within & (tall >= size * .75) & (tall <= size * 1.3) & (wide <= size * 1.5) & \
            (wide >= tall * .2)
        if letters[1:].sum() >= 3:
            return True
    return False


def _one_text_block(lines, core):
    """Whether lines are one block of lettering in the middle of core: at least two
    words, spaced like words and lines rather than like features of a face or separate
    shouts, with room above and below, as a cut through a caption leaves none."""
    if lines is None or sum(len(words) for _, _, words in lines) < 2:
        return False
    middle = (min(words[0][0] for _, _, words in lines) + max(words[-1][1] for _, _, words in lines)) // 2
    rows = np.flatnonzero(core[:, middle])
    if not len(rows) or lines[0][0] - rows[0] < lines[0][1] - lines[0][0] \
            or rows[-1] - lines[-1][1] < lines[-1][1] - lines[-1][0]:
        return False
    for number, (top, bottom, words) in enumerate(lines):
        height = bottom - top
        if any(left - previous_right > height * 1.5
               for (_, previous_right), (left, _) in zip(words, words[1:])):
            return False
        if number and top - lines[number - 1][1] > height:
            return False
    return True


def _layout(holes, lines, lettering, filled, safe, max_scale, pad, words_apart=False, centered=False, passages=None):
    """The largest scale, up to max_scale, at which the lettering fits in safe, with its
    pieces [((top, bottom, left, right), (x, y))] to paste at that scale: the whole
    block, or every word on its own where lines of words re-wrap to grow more. pad
    keeps the edges round the ink; with words_apart, a word's padding stops halfway to
    the next word."""
    blocks = _text_blocks(lines) if lines is not None else []
    if passages is not None or len(blocks) > 1:
        # Scale and center each passage in its own balloon, even when its words
        # cannot re-wrap. Scaling their combined bounding box stretches the blank
        # gap too, pulling both passages away from their respective centers.
        inputs = []
        if passages is not None:
            for number in (1, 2):
                part = passages == number
                own = (holes & part).astype(np.uint8)
                inputs.append((own, _text_lines(own), (lettering & part).astype(np.uint8),
                               (filled & part).astype(np.uint8), (safe & part).astype(np.uint8)))
        else:
            for (start, stop), part in zip(blocks, _block_parts(lines, filled, blocks)):
                own = np.zeros_like(holes)
                own[lines[start][0]:lines[stop - 1][1]] = holes[lines[start][0]:lines[stop - 1][1]]
                inputs.append((own, lines[start:stop], lettering, (filled & part).astype(np.uint8),
                               (safe & part).astype(np.uint8)))
        fitted = [_layout(*values, max_scale, pad, words_apart, centered) for values in inputs]
        scale = min(value[0] for value in fitted)
        pieces = []
        for values, (own_scale, own_pieces) in zip(inputs, fitted):
            if own_scale > scale:
                _, own_pieces = _layout(*values, scale, pad, words_apart, centered)
            pieces.extend(own_pieces)
        return scale, pieces
    h, w = filled.shape
    ink_ys, ink_xs = np.nonzero(holes)
    top, bottom = int(ink_ys.min()), int(ink_ys.max()) + 1
    left, right = int(ink_xs.min()), int(ink_xs.max()) + 1
    ink_box = lettering[max(0, top - pad):bottom + pad, max(0, left - pad):right + pad]
    box_x, box_y = max(0, left - pad), max(0, top - pad)
    centers = [(box_x + ink_box.shape[1] / 2, box_y + ink_box.shape[0] / 2)]
    distance = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
    _, _, _, deepest = cv2.minMaxLoc(distance)
    body_center = (float(deepest[0]), float(deepest[1]))
    centers = [body_center] if centered else centers + [body_center]
    scale, center = max(((_largest_scale(ink_box, safe, c, max_scale), c) for c in centers),
                        key=lambda option: option[0])
    # Horizontal lettering re-wraps to use the bubble's full height; an oval
    # bubble otherwise stops the widest line at its sides long before that.
    pieces = [((box_y, box_y + ink_box.shape[0], box_x, box_x + ink_box.shape[1]),
               (center[0] - ink_box.shape[1] * scale / 2, center[1] - ink_box.shape[0] * scale / 2))]
    if lines is not None:
        wrapped_scale, layout = _reflowed(lines, safe, max_scale)
        if layout is not None and wrapped_scale > scale + .02:
            scale, pieces = wrapped_scale, []
            for (number, word_left, word_right), word_x, word_y in layout:
                line_top, line_bottom, words = lines[number]
                # Padding keeps anti-aliased edges, but never reaches a neighbouring line.
                above = min(pad, (line_top - lines[number - 1][1]) // 2) if number else pad
                below = min(pad, (lines[number + 1][0] - line_bottom) // 2) if number + 1 < len(lines) else pad
                before = after = pad
                if words_apart:
                    place = words.index((word_left, word_right))
                    before = min(pad, (word_left - words[place - 1][1]) // 2) if place else pad
                    after = min(pad, (words[place + 1][0] - word_right) // 2) if place + 1 < len(words) else pad
                box = (max(0, line_top - above), min(h, line_bottom + below),
                       max(0, word_left - before), min(w, word_right + after))
                pieces.append((box, (word_x - (word_left - box[2]) * scale,
                                     word_y - (line_top - box[0]) * scale)))
    return scale, pieces


def _upright_strokes(lines, holes):
    """How many upright strokes, as tall as the tallest line nearly, the lines hold."""
    tallest = max(bottom - top for top, bottom, _ in lines)
    return sum(len(_runs(holes[top:bottom].sum(axis=0) >= tallest * .6)) for top, bottom, _ in lines)


def _scaled_pieces(image, x, y, lettering, paper, pieces, scale, soft=False, background=None, passages=None):
    """Each piece of a bubble's lettering scaled and placed on the page, clipped to it:
    [(top, left, scaled BGR, mask of what lands)]; with soft, the mask is a 0-1 cover
    with smooth edges."""
    page_h, page_w = image.shape[:2]
    h, w = lettering.shape
    original = image[y:y + h, x:x + w]
    opacity = None
    if background is not None:
        # Separate black lettering from the art showing through its paper. Only
        # the ink moves; the background reconstructed under it stays in place.
        opacity = np.clip(1 - original.astype(np.float32) / np.maximum(background, 1), 0, 1).max(axis=2)
        opacity *= lettering
    inks = []
    for (top, bottom, left, right), (paste_x, paste_y) in pieces:
        mask = lettering[top:bottom, left:right]
        if passages is not None:
            owner = _piece_passage((top, bottom, left, right), passages)
            mask = mask & (passages[top:bottom, left:right] == owner)
        source = original[top:bottom, left:right].copy()
        if opacity is not None:
            source[:] = 0
        else:
            source[mask == 0] = paper
        new_w, new_h = max(1, round((right - left) * scale)), max(1, round((bottom - top) * scale))
        scaled = cv2.resize(source, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        if opacity is not None:
            scaled_mask = cv2.resize(opacity[top:bottom, left:right], (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        elif soft:
            scaled_mask = cv2.resize(mask.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            scaled_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        page_x, page_y = x + round(paste_x), y + round(paste_y)
        x0, y0 = max(0, -page_x), max(0, -page_y)
        x1, y1 = min(new_w, page_w - page_x), min(new_h, page_h - page_y)
        if x1 > x0 and y1 > y0:
            inks.append((page_y + y0, page_x + x0, scaled[y0:y1, x0:x1], scaled_mask[y0:y1, x0:x1]))
    return inks


def _spilled(pieces, scale, target, x, y, page_shape, blocks=None, passages=None):
    """A bubble's layout at scale magnified about its middle to target, for text that
    spills past the bubble's edge. Joined passages keep independent centers.
    None means the result would cross the page edge or another passage, so the
    caller must try a smaller scale instead of shifting the text off center."""
    if passages is not None or blocks is not None and len(blocks) > 1:
        placed, bounds = [], []
        if passages is not None:
            groups = [[(box, point) for box, point in pieces if _piece_passage(box, passages) == number]
                      for number in (1, 2)]
        else:
            groups = [[(box, point) for box, point in pieces if top <= (box[0] + box[1]) / 2 <= bottom]
                      for top, bottom in blocks]
        for own in groups:
            if not own:
                continue
            enlarged = _spilled(own, scale, target, x, y, page_shape)
            if enlarged is None:
                return None
            spans = [(px, py, px + (box[3] - box[2]) * target, py + (box[1] - box[0]) * target)
                     for box, (px, py) in enlarged]
            left, upper = min(p[0] for p in spans), min(p[1] for p in spans)
            right, lower = max(p[2] for p in spans), max(p[3] for p in spans)
            if any(left < r and right > l and upper < b and lower > t for l, t, r, b in bounds):
                return None
            bounds.append((left, upper, right, lower))
            placed.extend(enlarged)
        return placed
    page_h, page_w = page_shape
    spans = np.array([(paste_x, paste_y, paste_x + (right - left) * scale, paste_y + (bottom - top) * scale)
                      for (top, bottom, left, right), (paste_x, paste_y) in pieces])
    middle_x = (spans[:, 0].min() + spans[:, 2].max()) / 2
    middle_y = (spans[:, 1].min() + spans[:, 3].max()) / 2
    grow = target / scale
    if (x + middle_x + (spans[:, 0].min() - middle_x) * grow < 0 or
            x + middle_x + (spans[:, 2].max() - middle_x) * grow > page_w or
            y + middle_y + (spans[:, 1].min() - middle_y) * grow < 0 or
            y + middle_y + (spans[:, 3].max() - middle_y) * grow > page_h):
        return None
    return [(box, (middle_x + (paste_x - middle_x) * grow, middle_y + (paste_y - middle_y) * grow))
            for box, (paste_x, paste_y) in pieces]


def _spill_backing(inks, filled, x, y, line_height, page_shape):
    """Where text that spills past its bubble needs paper behind it: its lines filled out
    across the spaces between letters, words and lines, with a rim, outside the bubble.
    Returns (top, left, mask) in page coordinates."""
    across, down = max(3, round(line_height * 1.2)), max(3, round(line_height * .8))
    rim = max(2, round(line_height * .15))
    reach = max(across, down) + rim + 1
    top = max(0, min(ink_y for ink_y, _, _, _ in inks) - reach)
    left = max(0, min(ink_x for _, ink_x, _, _ in inks) - reach)
    bottom = min(page_shape[0], max(ink_y + scaled.shape[0] for ink_y, _, scaled, _ in inks) + reach)
    right = min(page_shape[1], max(ink_x + scaled.shape[1] for _, ink_x, scaled, _ in inks) + reach)
    text = np.zeros((bottom - top, right - left), np.uint8)
    for ink_y, ink_x, scaled, scaled_mask in inks:
        dark = scaled_mask & (cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY) < INK_LEVEL)
        text[ink_y - top:ink_y - top + dark.shape[0], ink_x - left:ink_x - left + dark.shape[1]] |= dark
    lines = np.zeros_like(text)
    for line_top, line_bottom in _runs(text.any(axis=1)):
        # Each line is filled out from its first letter to its last; texts side by side
        # stay apart.
        runs = _runs(text[line_top:line_bottom].any(axis=0))
        start, end = runs[0]
        for run_start, run_end in runs[1:] + [(np.inf, np.inf)]:
            if run_start - end > across:
                lines[line_top:line_bottom, start:end] = 1
                start = run_start
            end = run_end
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((down, 1), np.uint8))
    backing = cv2.dilate(lines, _disk(rim)) > 0
    h, w = filled.shape
    rows = slice(max(top, y), min(bottom, y + h))
    columns = slice(max(left, x), min(right, x + w))
    if rows.stop > rows.start and columns.stop > columns.start:
        backing[rows.start - top:rows.stop - top, columns.start - left:columns.stop - left] &= \
            filled[rows.start - y:rows.stop - y, columns.start - x:columns.stop - x] == 0
    return top, left, backing


def _edged_letters(gray):
    """Letter-sized dark marks ringed by white, as lettering laid on screentone, a
    gradient or black is edged to stay legible: (mask of them, their median height)."""
    page_h = gray.shape[0]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < INK_LEVEL).astype(np.uint8), connectivity=8)
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    sized = (heights >= max(8, page_h * .005)) & (heights <= page_h * .05) & \
        (stats[:, cv2.CC_STAT_WIDTH] <= heights * 8)
    sized[0] = False
    marks = sized[labels]
    # Each pixel round a mark counts for the mark nearest it. Letters set close leave
    # little white between them, so other letters never count against one.
    nearest = cv2.dilate(np.where(marks, labels, 0).astype(np.float32), _disk(3)).astype(np.int64)
    ring = (nearest > 0) & (cv2.dilate(marks.astype(np.uint8), _disk(1)) == 0)
    total = np.bincount(nearest[ring], minlength=count)
    bright = np.bincount(nearest[ring & (gray >= WHITE_LEVEL)], minlength=count)
    edged = sized & (total > 0) & (bright >= total * .8)
    return edged[labels].astype(np.uint8), float(np.median(heights[edged])) if edged.any() else 0.


def _edged_specks(gray, letters, lines):
    """Marks on the lines beside the letters, ringed by white too: punctuation, a
    letter set close to its neighbours, the dots of an ellipsis running off a word.
    Each is found next to the letters or to another such mark. The dots of a screen
    have their neighbours round them instead."""
    line_height = float(np.median([bottom - top for top, bottom, _ in lines]))
    reach = max(2, round(line_height * .6))
    bands = np.zeros(gray.shape[0], bool)
    for top, bottom, _ in lines:
        bands[max(0, round(top - line_height * .3)):round(bottom + line_height * .3)] = True
    dark = ((gray < INK_LEVEL) & (letters == 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    white = gray >= WHITE_LEVEL
    edged = np.zeros(count, bool)
    for index in range(1, count):
        x, y, w, h, area = (int(value) for value in stats[index])
        if area < 2 or h > line_height * 1.5 or w > line_height * 3 or not bands[y + h // 2]:
            continue
        left, top = max(0, x - 3), max(0, y - 3)
        mark = (labels[top:y + h + 3, left:x + w + 3] == index).astype(np.uint8)
        ring = (cv2.dilate(mark, _disk(2)) > 0) & (mark == 0) & (letters[top:y + h + 3, left:x + w + 3] == 0)
        edged[index] = ring.any() and white[top:y + h + 3, left:x + w + 3][ring].mean() >= .8
    specks = np.zeros_like(letters)
    for _ in range(4):
        reached = np.zeros(count, bool)
        reached[labels[cv2.dilate(letters | specks, _disk(reach)) > 0]] = True
        grown = (edged & reached)[labels].astype(np.uint8)
        if np.array_equal(grown, specks):
            break
        specks = grown
    return specks


def _joined_words(lines, holes):
    """lines with words cut apart wrongly joined again: punctuation alone, as an
    ellipsis set off its word, joins the word before it, or after it at the start
    of a line; a gap under half the text's usual word gap, as round a narrow I in a
    tightly set font, is no word gap."""
    joined_lines = []
    for top, bottom, words in lines:
        joined, lettered = [], []
        for left, right in words:
            rows = np.flatnonzero(holes[top:bottom, left:right].any(axis=1))
            letter = rows[-1] - rows[0] + 1 >= (bottom - top) * .5
            if joined and not (letter and lettered[-1]):
                joined[-1], lettered[-1] = (joined[-1][0], right), letter or lettered[-1]
            else:
                joined.append((left, right))
                lettered.append(letter)
        joined_lines.append((top, bottom, joined))
    gaps = [after[0] - before[1] for _, _, words in joined_lines for before, after in zip(words, words[1:])]
    if len(gaps) < 3:
        return joined_lines
    least = float(np.median(gaps)) * .5
    result = []
    for top, bottom, words in joined_lines:
        kept = [words[0]]
        for left, right in words[1:]:
            if left - kept[-1][1] < least:
                kept[-1] = (kept[-1][0], right)
            else:
                kept.append((left, right))
        result.append((top, bottom, kept))
    return result


def _main_block(own, lines):
    """own with only its most inked block of lines, as a caption box's lettering
    without the strokes of a face below the box, which its white edge reaches: marks
    taller than two lines go, and so do marks beside the block's columns or two lines
    past it; blocks part at lines still too tall for lettering or at a gap of two
    lines."""
    typical = float(np.median([bottom - top for top, bottom, _ in lines]))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(own, connectivity=8)
    letter_sized = stats[:, cv2.CC_STAT_HEIGHT] <= typical * 2
    letter_sized[0] = False
    own = letter_sized[labels].astype(np.uint8)
    for _ in range(2):
        lines = _text_lines(own) if own.any() else None
        if lines is None:
            return np.zeros_like(own)
        blocks, block = [], []
        for line in lines:
            tall = line[1] - line[0] > typical * 2.5
            if tall or block and line[0] - block[-1][1] > typical * 2:
                blocks.append(block)
                block = []
            if not tall:
                block.append(line)
        blocks = [block for block in blocks + [block] if block]
        if not blocks:
            return np.zeros_like(own)
        block = max(blocks, key=lambda block: own[block[0][0]:block[-1][1]].sum())
        left = min(words[0][0] for _, _, words in block) - round(typical)
        own[:, :max(0, left)] = 0
        own[:, max(words[-1][1] for _, _, words in block) + round(typical):] = 0
        own[:max(0, block[0][0] - round(typical * 2))] = 0
        own[block[-1][1] + round(typical * 2):] = 0
    kept = np.zeros_like(own)
    kept[block[0][0]:block[-1][1]] = own[block[0][0]:block[-1][1]]
    return kept


def _letter_edge(own, white, longest):
    """The width of the white round the letters of own that have tone beyond it, or
    None when too few have: a gradient fading to white leaves some letters on paper,
    but lettering all on paper is a bubble's own."""
    distance, nearest = cv2.distanceTransformWithLabels((own == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                        labelType=cv2.DIST_LABEL_CCOMP)
    count = int(nearest.max()) + 1
    edges, open_ = np.full(count, longest), np.ones(count, bool)
    for radius in range(2, longest + 1):
        ring = (distance > radius - 1) & (distance <= radius)
        total = np.bincount(nearest[ring], minlength=count)
        bright = np.bincount(nearest[ring & white], minlength=count)
        # Past where its neighbours are nearer, a letter has no ring to judge.
        ended = open_ & (total > 0) & (bright < total * .75)
        edges[ended] = radius - 1
        open_ &= ~ended
    letters = np.unique(nearest[own > 0])
    toned = edges[letters][edges[letters] < longest]
    if len(toned) < max(2, len(letters) * .25):
        return None
    return int(np.median(toned))


def _looks_like_outside_caption(own):
    """Require multiple rows of consistently sized outlined lettering."""
    stats = cv2.connectedComponentsWithStats(own, connectivity=8)[2][1:]
    if len(stats) < 8:
        return False
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    height = np.median(heights)
    if np.mean((heights >= height * .7) & (heights <= height * 1.35)) < .8:
        return False
    density = own.sum(axis=1)
    rows = _runs(density >= max(3, density.max() * .17))
    return sum(height * .65 <= bottom - top <= height * 1.35 for top, bottom in rows) >= 2


def _toned_texts(gray, letters, typical, taken, outside=False):
    """Blocks of edged letters that read as lines of words: [(x, y, letters, edge)],
    edge being the width of the white round them."""
    white = gray >= WHITE_LEVEL
    reach = max(3, round(typical * .8))
    count, groups, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(letters, _disk(reach)), connectivity=8)
    texts = []
    for index in range(1, count):
        x, y, w, h = (int(value) for value in stats[index, :4])
        own = letters[y:y + h, x:x + w] & (groups[y:y + h, x:x + w] == index).astype(np.uint8)
        if taken[y:y + h, x:x + w][own > 0].any():
            continue
        if outside and _looks_like_outside_caption(own):
            bright = white[y:y + h, x:x + w]
            edge = _letter_edge(own, bright, 12)
            if edge is None and bright.mean() >= .72:
                # Narration can use a white margin instead of a visible outline.
                edge = 2
            if edge is not None and edge >= 2:
                texts.append((x, y, own, edge, True))
                continue
        lines = _text_lines(own)
        if lines is None:
            continue
        if max(bottom - top for top, bottom, _ in lines) > np.median([bottom - top for top, bottom, _ in lines]) * 2.5:
            own = _main_block(own, lines)
            ys, xs = np.nonzero(own)
            if not len(ys):
                continue
            top, left = max(0, ys.min() - reach), max(0, xs.min() - reach)
            own = own[top:ys.max() + 1 + reach, left:xs.max() + 1 + reach]
            x, y, h, w = x + left, y + top, own.shape[0], own.shape[1]
            lines = _text_lines(own)
            if lines is None:
                continue
        # Four letters at least, all of about one height, in lines of about one size
        # with upright strokes; a logo's mixed strokes or the curves of a drawing are not.
        heights = [bottom - top for top, bottom, _ in lines]
        sizes = cv2.connectedComponentsWithStats(own, connectivity=8)[2][1:, cv2.CC_STAT_HEIGHT]
        sizes = sizes[sizes >= np.median(heights) * .5]
        if len(sizes) < 4 or sizes.std() > sizes.mean() * .15 or max(heights) > np.median(heights) * 2.5 \
                or _upright_strokes(lines, own) < 3:
            continue
        # The white edge is a few pixels wide with tone beyond it; lettering on white
        # paper is a bubble's own.
        edge = 0
        for radius in range(2, 9):
            ring = (cv2.dilate(own, _disk(radius)) > 0) & (cv2.dilate(own, _disk(radius - 1)) == 0)
            if not ring.any() or white[y:y + h, x:x + w][ring].mean() < .75:
                break
            edge = radius
        if edge > 5:
            # Letters on tone have shown tone beyond their edge already.
            edge = _letter_edge(own, white[y:y + h, x:x + w], 7)
            if edge is None or edge < 2:
                continue
        else:
            if edge < 2:
                continue
            beyond = (cv2.dilate(own, _disk(edge + 6)) > 0) & (cv2.dilate(own, _disk(edge + 2)) == 0)
            if (~white[y:y + h, x:x + w][beyond]).mean() < .3:
                continue
        texts.append((x, y, own, edge, False))
    return texts


def _smooth_tone(window, usable, sigma=5.):
    """The local mean colour of window, taken from usable pixels only and carried
    across the rest."""
    weight = usable.astype(np.float32)
    spread = cv2.GaussianBlur(weight, (0, 0), sigma)
    total = cv2.GaussianBlur(window.astype(np.float32) * weight[..., None], (0, 0), sigma)
    smooth = np.clip(total / np.maximum(spread, 1e-6)[..., None], 0, 255).astype(np.uint8)
    far = (spread < .02).astype(np.uint8)
    if far.any():
        smooth = cv2.inpaint(smooth, far, 5, cv2.INPAINT_TELEA)
    return smooth


def _tone_region(gray, hole, smooth, speck):
    """The stretch of tone round lettering, up to the first outline, drawn line or
    other lettering: where the page, blurred past its screen's dots and with the
    lettering taken out, changes slowly. A coarser screen takes a stronger blur.
    Returns (region, all such slow-changing tone in the window), or None if the
    lettering sits on no such stretch or a drawn line runs into it. Islands and
    edges smaller than speck are the screen's own."""
    plain = np.where(hole, cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), gray).astype(np.float32)
    hole_area = int(hole.sum())
    found = walls = None
    for sigma in (3., 4.5, 6.):
        blurred = cv2.GaussianBlur(plain, (0, 0), sigma)
        slope = np.hypot(cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)) / 8
        calm = (slope <= 6).astype(np.uint8)
        if walls is None:
            # An outline or a drawn line the finest blur shows, a long thin band round
            # dark ink, stays a wall the region does not spread past under the stronger
            # blurs that smooth a coarse screen's dots, and the box round a caption with
            # it; a screen's dots are no thin band, and where two tones meet is no ink.
            count, bands, stats, _ = cv2.connectedComponentsWithStats(1 - calm, connectivity=8)
            wide, tall, area = (stats[:, index] for index in
                                (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
            inked = np.bincount(bands[cv2.dilate((gray < 80).astype(np.uint8), _disk(3)) > 0], minlength=count)
            thin = (np.maximum(wide, tall) >= np.sqrt(speck) * 3) & (area <= (wide + tall) * 8 * sigma) & \
                (inked >= np.maximum(wide, tall))
            thin[0] = False
            walls = thin[bands]
        count, labels = cv2.connectedComponents(calm & ~walls if sigma > 3 else calm, connectivity=4)
        votes = np.bincount(labels[hole], minlength=count)
        votes[0] = 0
        best = int(votes.argmax())
        if votes[best] < hole_area * .5:
            continue
        found = (labels == best).astype(np.uint8), calm > 0
        if found[0].sum() >= hole_area * 3:
            break
    if found is None:
        return None
    region, calm = found
    # A drawn line running into the lettering would have to be drawn on under it.
    count, edges, stats, _ = cv2.connectedComponentsWithStats((~calm).astype(np.uint8), connectivity=8)
    drawn = stats[:, cv2.CC_STAT_AREA] >= speck
    drawn[0] = False
    ring = (cv2.dilate(hole.astype(np.uint8), _disk(3)) > 0) & ~hole
    if drawn[edges][ring].sum() > ring.sum() * .01:
        return None
    count, islands, stats, _ = cv2.connectedComponentsWithStats(_fill_holes(region) - region, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < speck
    small[0] = False
    return region.astype(bool) | small[islands], calm


def _tone_fill(window, hole, sources, smooth):
    """window with every hole pixel taken from real tone beside the hole, a whole or
    a part of the hole's height or width away so a screen's dots stay whole, its
    shade moved to the smooth tone where it lands. sources are masks of pixels to
    take from, the best first; what none reaches is inpainted."""
    source = window.astype(np.float32)
    shade = smooth.astype(np.float32)
    result = source.copy()
    h, w = hole.shape
    rest = np.zeros((h, w), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    for index in range(1, count):
        ys, xs = np.nonzero(labels == index)
        tall, wide = int(stats[index, cv2.CC_STAT_HEIGHT]) + 2, int(stats[index, cv2.CC_STAT_WIDTH]) + 2
        offsets = [(0, sign * tall // part) for part in (1, 2, 3) for sign in (-1, 1)] + \
            [(sign * wide // part, 0) for part in (1, 2) for sign in (-1, 1)]
        left = np.ones(len(ys), bool)
        for usable in sources:
            reached = []
            for dx, dy in offsets:
                ty, tx = ys + dy, xs + dx
                ok = left & (ty >= 0) & (ty < h) & (tx >= 0) & (tx < w)
                ok[ok] = usable[ty[ok], tx[ok]]
                reached.append(ok)
            # The offset reaching most tone goes first; the others fill what it misses.
            for choice in np.argsort([-ok.sum() for ok in reached], kind="stable"):
                dx, dy = offsets[choice]
                use = left & reached[choice]
                from_y, from_x = ys[use] + dy, xs[use] + dx
                result[ys[use], xs[use]] = source[from_y, from_x] - shade[from_y, from_x] + shade[ys[use], xs[use]]
                left &= ~use
        rest[ys[left], xs[left]] = 1
    result = np.clip(result, 0, 255).round().astype(np.uint8)
    return cv2.inpaint(result, rest, 3, cv2.INPAINT_TELEA) if rest.any() else result


def _stood_on(safe, marks):
    """The parts of safe that marks stand on, or all of safe if they stand on none:
    words re-wrap within their own box, not onto calm tone past its outline."""
    count, parts = cv2.connectedComponents(safe, connectivity=8)
    under = np.unique(parts[(marks > 0) & (parts > 0)])
    if not len(under) or len(under) == count - 1:
        return safe
    return np.isin(parts, under).astype(safe.dtype)


def _outside_plan(text, window, allowed, max_scale):
    """Scale the outlined lettering in place and repair only its old footprint."""
    cut = text['cut']
    hole = text['hole']
    if not allowed[hole].all():
        return None
    ys, xs = np.nonzero(cut)
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1
    ink = cut[top:bottom, left:right]
    center = ((left + right) / 2, (top + bottom) / 2)
    scale = _largest_scale(ink, allowed, center, min(max_scale, 1.75))
    if scale < 1.05:
        return None
    pieces = [((top, bottom, left, right),
               (center[0] - ink.shape[1] * scale / 2, center[1] - ink.shape[0] * scale / 2))]
    width, height = round(ink.shape[1] * scale), round(ink.shape[0] * scale)
    dest_x, dest_y = round(center[0] - width / 2), round(center[1] - height / 2)
    footprint = hole.copy().astype(np.uint8)
    footprint[dest_y:dest_y + height, dest_x:dest_x + width] |= cv2.resize(
        ink, (width, height), interpolation=cv2.INTER_NEAREST)
    repaired = cv2.inpaint(window, hole.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return dict(x=text['x'], y=text['y'], filled=footprint, lettering=cut, borders=[],
                paper=np.array([255, 255, 255], np.uint8), fit=(scale, pieces), spill=None,
                line_height=0., erase=(hole, repaired))


def _caption_ellipsis(gray, marks):
    """Keep a separate, centered line of three outlined dots with its caption."""
    rows = _runs(marks.sum(axis=1))
    letter_height = float(np.median([bottom - top for top, bottom in rows]))
    bottom = rows[-1][1]
    _, xs = np.nonzero(marks)
    center = (xs.min() + xs.max()) / 2
    reach = (xs.max() - xs.min()) * .32
    left, right = max(0, round(center - reach)), min(gray.shape[1], round(center + reach + 1))
    end = bottom + round(letter_height * 1.8)
    window = gray[bottom:end, left:right]
    if window.size == 0:
        return
    count, labels, stats, centers = cv2.connectedComponentsWithStats((window < INK_LEVEL).astype(np.uint8), connectivity=8)
    dots = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if (not 2 <= height <= letter_height * .43 or not .65 * height <= width <= height * 1.8
                or area < width * height * .5 or y == 0 or y + height == window.shape[0]):
            continue
        x0, y0 = max(0, x - 2), max(0, y - 2)
        crop = np.s_[y0:y + height + 2, x0:x + width + 2]
        dot = (labels[crop] == index).astype(np.uint8)
        ring = (cv2.dilate(dot, _disk(2)) > 0) & (dot == 0)
        if ring.any() and (window[crop][ring] >= WHITE_LEVEL).mean() >= .8:
            dots.append(index)
    dots.sort(key=lambda index: centers[index][0])
    for a, b, c in zip(dots, dots[1:], dots[2:]):
        group = [a, b, c]
        x, y = centers[group].T
        gaps = np.diff(x)
        sizes = stats[group, cv2.CC_STAT_HEIGHT]
        if (np.ptp(y) <= sizes.min() * .45 and sizes.max() <= sizes.min() * 1.6
                and gaps.min() >= sizes.min() and gaps.max() <= 2.7 * sizes.max()
                and gaps.max() <= gaps.min() * 1.35):
            marks[bottom:bottom + window.shape[0], left:right] |= np.isin(labels, group).astype(np.uint8)
            break


def _toned_plans(image, gray, taken, max_scale, cancelled, *, toned=True, outside=False):
    """Plans for lettering edged in white on screentone, a gradient or black, as in
    toned bubbles, caption boxes and narration over the art. Such text grows over the
    smooth tone round it, never past an outline or a drawn line, and stays near its
    place; texts sharing one stretch of tone split it between them."""
    letters, typical = _edged_letters(gray)
    if not typical:
        return []
    page_h, page_w = gray.shape
    prepared = []
    claim = np.zeros(gray.shape, np.int32)
    for number, (x, y, own, edge, caption) in enumerate(_toned_texts(gray, letters, typical, taken, outside), 1):
        if not toned and not caption:
            continue
        ink_ys, ink_xs = np.nonzero(own)
        middle_x, middle_y = x + (ink_xs.min() + ink_xs.max() + 1) / 2, y + (ink_ys.min() + ink_ys.max() + 1) / 2
        reach = max(np.ptp(ink_xs), np.ptp(ink_ys)) * max_scale * .625 + edge * max_scale + 4
        left, top = max(0, int(middle_x - reach) - 20), max(0, int(middle_y - reach) - 20)
        right, bottom = min(page_w, int(middle_x + reach) + 21), min(page_h, int(middle_y + reach) + 21)
        window_gray = gray[top:bottom, left:right]
        marks = np.zeros(window_gray.shape, np.uint8)
        marks[y - top:y - top + own.shape[0], x - left:x - left + own.shape[1]] = own
        lines = _text_lines(marks, horizontal=caption)
        if lines:
            marks |= _edged_specks(window_gray, marks, lines)
            lines = _text_lines(marks, horizontal=caption)
        if not lines and not caption:
            continue
        lines = _joined_words(lines, marks) if lines else []
        if caption:
            _caption_ellipsis(window_gray, marks)
        # The lettering is cut out with its white edge.
        cut = _fill_holes(cv2.dilate(marks, _disk(edge + 1)) & ((window_gray >= 160) | (cv2.dilate(marks, _disk(1)) > 0)))
        hole = cv2.dilate(cut, _disk(2)) > 0
        claim[top:bottom, left:right][hole] = number
        rows, columns = np.ogrid[top:bottom, left:right]
        near = (np.abs(columns - middle_x) <= reach) & (np.abs(rows - middle_y) <= reach)
        # Lines set close may run together, a line twice another's height; their words
        # cannot be told in reading order, and the lettering grows as one block.
        heights = [line_bottom - line_top for line_top, line_bottom, _ in lines]
        prepared.append(dict(number=number, x=left, y=top, marks=marks, lines=lines, cut=cut, hole=hole,
                             edge=edge, near=near, caption=caption,
                             wrap=bool(heights) and max(heights) <= min(heights) * 2))
    if not prepared:
        return []
    # Each pixel belongs to the text nearest it.
    _, nearest = cv2.distanceTransformWithLabels((claim == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    owners = np.zeros(int(nearest.max()) + 1, np.int32)
    owners[nearest[claim != 0]] = claim[claim != 0]
    nearest = owners[nearest]
    plans = []
    for text in prepared:
        if cancelled is not None and cancelled():
            break
        x, y, hole = text['x'], text['y'], text['hole']
        h, w = hole.shape
        window = image[y:y + h, x:x + w]
        available = (nearest[y:y + h, x:x + w] == text['number']) & ~taken[y:y + h, x:x + w]
        if text['caption']:
            plan = _outside_plan(text, window, available.astype(np.uint8), max_scale)
            if plan is not None:
                plans.append(plan)
            continue
        speck = float(np.median([bottom - top for top, bottom, _ in text['lines']])) ** 2
        found = _tone_region(gray[y:y + h, x:x + w], hole, _smooth_tone(window, ~hole), speck)
        if found is None:
            continue
        region, calm = found
        area = (region & text['near'] & available).astype(np.uint8)
        pad = text['edge'] + 2
        # The white edge grows with the text and must stay on the tone too: the margin
        # kept for it is sized for a scale at least the one reached.
        guess = min(max_scale, 2.)
        for attempt in range(4):
            if attempt == 3:
                guess = max_scale
            safe = _stood_on(cv2.erode(area, _disk(round(text['edge'] * guess) + 2), borderValue=0), text['marks'])
            scale, pieces = _layout(text['marks'], text['lines'] if text['wrap'] else None, text['cut'], area,
                                    safe, max_scale, pad, words_apart=True)
            if scale <= guess + .01:
                break
            guess = scale
        if scale < 1.05:
            continue
        usable = region & ~hole
        tone = _tone_fill(window, hole, (usable, calm & ~hole), _smooth_tone(window, usable))
        plans.append(dict(x=x, y=y, filled=area, lettering=text['cut'], borders=[],
                          paper=np.array([255, 255, 255], np.uint8), fit=(scale, pieces), spill=None,
                          line_height=0., erase=(hole, tone)))
    return plans


def _light_text_lines(ink):
    """Recognize rows of light lettering before treating a dark shape as a balloon."""
    lines = _text_lines(ink)
    if lines is None:
        return None
    heights = [bottom - top for top, bottom, _ in lines]
    if max(heights) > np.median(heights) * 1.65 or _upright_strokes(lines, ink) < 3:
        return None
    if any(left - previous_right > (bottom - top) * 1.5
           for top, bottom, words in lines for (_, previous_right), (left, _) in zip(words, words[1:])):
        return None
    if sum(int(ink[top:bottom].sum()) for top, bottom, _ in lines) < ink.sum() * .97:
        return None
    return lines


def _light_passages(ink, filled):
    """Split passages whose rows overlap in joined black balloons."""
    if (labels := _diagonal_passages(ink, filled)) is not None:
        parts = [(ink & (labels == number), labels == number) for number in (1, 2)]
        lines = [_light_text_lines(own) for own, _ in parts]
        if all(lines):
            return [(own, part, words) for (own, part), words in zip(parts, lines)]
    if (lines := _light_text_lines(ink)) is not None:
        return [(ink, filled, lines)]

    ys, xs = np.nonzero(ink)
    min_passage_ink = len(xs) * .15
    rows, columns = np.ogrid[:ink.shape[0], :ink.shape[1]]
    # A gap through the lettering can separate passages even if the joined
    # balloon is too broad to have two distinct peaks in its distance field.
    for slope in (0., .125, -.125, .25, -.25):
        projection = np.unique(np.rint(xs - slope * ys).astype(int))
        gaps = np.diff(projection)
        for index in np.argsort(gaps)[::-1]:
            if gaps[index] < 3:
                break
            cut = (projection[index] + projection[index + 1]) / 2
            left = np.rint(columns - slope * rows) < cut
            first, second = ink & left, ink & ~left
            if min(first.sum(), second.sum()) < min_passage_ink:
                continue
            a, b = _light_text_lines(first), _light_text_lines(second)
            if not a or not b or len(a) < 2 or len(b) < 2:
                continue
            if max(a[0][0], b[0][0]) >= min(a[-1][1], b[-1][1]):
                continue
            # Let the split follow the text through the overlap. Each resized
            # passage gets its own area even where the balloons share a border.
            first_distance = cv2.distanceTransform(1 - first, cv2.DIST_L2, 3)
            second_distance = cv2.distanceTransform(1 - second, cv2.DIST_L2, 3)
            nearer = first_distance <= second_distance
            return [(first, nearer, a), (second, ~nearer, b)]
    return []


def _dark_bubble_plans(image, gray, taken, max_scale, cancelled):
    """Find outlined dark balloons and keep enlarged light text inside them."""
    page_h, page_w = gray.shape
    minimum, maximum = max(400, gray.size * .0015), gray.size * .12
    reverse = 255 - gray
    _, labels, stats, _ = cv2.connectedComponentsWithStats((reverse >= WHITE_LEVEL).astype(np.uint8), connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    plans = []
    for index in np.flatnonzero((areas >= minimum) & (areas <= maximum)):
        if cancelled is not None and cancelled():
            break
        x, y, w, h = map(int, stats[index, :4])
        if index == 0 or x == 0 or y == 0 or x + w == page_w or y + h == page_h:
            continue
        box = np.s_[y:y + h, x:x + w]
        region = (labels[box] == index).astype(np.uint8)
        filled = _fill_holes(region)
        if taken[box][filled > 0].any() or not _outlined(reverse, filled, x, y, fraction=.6):
            continue
        ink = (filled - region) & (gray[box] >= INK_LEVEL).astype(np.uint8)
        if not 30 <= ink.sum() <= filled.sum() * .35 or _solidity(filled) < .8:
            continue
        passages = _light_passages(ink, filled)
        if not passages:
            continue
        paper = np.median(image[box][region > 0], axis=0).astype(np.uint8)
        margin = 3 if len(passages) > 1 else max(3, min(6, round(min(w, h) * .025)))
        safe = cv2.erode(filled, _disk(margin), borderValue=0)
        for own, part, lines in passages:
            body = filled & part
            room = safe & cv2.erode(part.astype(np.uint8), _disk(2), borderValue=1)
            lettering = cv2.dilate(own, _disk(2)) & body
            scale, pieces = _layout(own, lines, lettering, body, room, max_scale, 2, words_apart=True)
            if scale < 1.05:
                continue
            plans.append(dict(x=x, y=y, filled=body, lettering=lettering, borders=[], paper=paper,
                              fit=(scale, pieces), spill=False, light_ink=True))
            taken[box] |= body > 0
    return plans


def enlarge_bubble_text(image, max_scale=1.5, cancelled=None, toned=True, spill=True, *, outside=False):
    """Returns (new image, bubbles changed). image is BGR uint8 and is not modified.
    Without spill, all text stays inside its bubble, at the size that fits there."""
    if max_scale <= 1.:
        return image.copy(), []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    page_h, page_w = gray.shape
    page_area = page_h * page_w
    white = (gray >= WHITE_LEVEL).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    minimum, maximum = max(400, page_area * .0015), page_area * .12

    def inside_page(x, y, w, h):
        # Bright regions on the page edge are margins or sky, not bubbles.
        return x > 0 and y > 0 and x + w < page_w and y + h < page_h

    shapes = []
    areas = stats[:, cv2.CC_STAT_AREA]
    whole = np.zeros(count, bool)
    for index in np.flatnonzero((areas >= minimum) & (areas <= maximum)):
        if index == 0:
            continue
        x, y, w, h = (int(value) for value in stats[index, :4])
        region = (labels[y:y + h, x:x + w] == index).astype(np.uint8)
        edges = sum((x == 0, y == 0, x + w == page_w, y + h == page_h))
        # A bubble may be cropped by one page edge. Require a clear dark outline
        # round its visible boundary, then apply the stricter word checks below.
        clipped = edges == 1 and _outlined(gray, _fill_holes(region), x, y, fraction=.6)
        if inside_page(x, y, w, h) or clipped:
            whole[index] = True
            shapes.append((x, y, region, None, clipped))
        # A bubble joined to a white shirt or sky by a thin neck, or with a spiky
        # glow, is cut out of its shapeless region; such cut pieces must hold words.
        shapes.extend((*piece, True) for piece in _bubble_pieces(region, x, y, minimum)
                      if inside_page(piece[0], piece[1], piece[2].shape[1], piece[2].shape[0]))
    # A glow whose white runs on between its spikes into a white wall, a white panel or
    # the page's margins has no outline of its own; closing the narrow gaps between its
    # spikes gives it one. White already taken whole is looked at again only where
    # closing cuts it into two large shapes, as a glow and the white panel round it,
    # not a bubble's white end from the dots of a gradient; like pieces cut out, such
    # a shape must hold lines of words.
    gap = 2
    closed = white & (cv2.dilate(1 - white, _disk(gap)) == 0)
    count, closed_labels, closed_stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=4)
    closed_parts = []
    for index in np.flatnonzero(closed_stats[:, cv2.CC_STAT_AREA] >= minimum):
        if index:
            x, y, w, h = (int(value) for value in closed_stats[index, :4])
            part = closed_labels[y:y + h, x:x + w] == index
            closed_parts.append((index, x, y, w, h, labels[y:y + h, x:x + w][part][0]))
    parts_of = np.bincount([label for *_, label in closed_parts], minlength=len(areas))
    for index, x, y, w, h, label in closed_parts:
        if not inside_page(x - gap, y - gap, w + 2 * gap, h + 2 * gap):
            continue
        if whole[label] and (parts_of[label] < 2 or closed_stats[index, cv2.CC_STAT_AREA] >= areas[label] * .7):
            continue
        x, y, w, h = x - gap, y - gap, w + 2 * gap, h + 2 * gap
        part = (closed_labels[y:y + h, x:x + w] == index).astype(np.uint8)
        region = white[y:y + h, x:x + w] & _fill_holes(cv2.dilate(part, _disk(gap)))
        if region.sum() <= maximum:
            shapes.append((x, y, region, None, True))
    plans = []
    # Pixels of bubbles already planned: a shape found two ways is changed once.
    taken = np.zeros(gray.shape, bool)
    for x, y, region, core, cut in shapes:
        if cancelled is not None and cancelled():
            break
        h, w = region.shape
        clipped = not inside_page(x, y, w, h)
        filled = _fill_holes(region)
        if taken[y:y + h, x:x + w][filled > 0].any():
            continue
        filled_area = int(filled.sum())
        holes = filled - region
        hole_area = int(holes.sum())
        sparse = hole_area < filled_area * .005
        if hole_area > filled_area * .45 or \
                hole_area < filled_area * .01 and not _small_lettering(filled, holes):
            continue
        # A short exclamation can occupy far less than half a percent of a large
        # bubble. Require a clear outline and readable words instead of rejecting
        # it just because the surrounding paper is large.
        if sparse and not _outlined(gray, filled, x, y, fraction=.6):
            continue
        # Speech bubbles and caption boxes are roughly convex; panel backgrounds
        # with figures cut into them are not.
        if _solidity(filled) < .8:
            continue
        crop_gray = gray[y:y + h, x:x + w]
        ink = (holes & (crop_gray < INK_LEVEL)).astype(np.uint8)
        marks, mark_labels, mark_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if marks <= 1:
            continue
        mark_areas = mark_stats[1:, cv2.CC_STAT_AREA]
        # A few specks in a pale area are not lettering.
        if mark_areas.sum() < (30 if sparse else max(30, filled_area * .003)):
            continue
        # Letters and kana are compact marks; long thin curves are drawing, such as
        # the closed eyes and mouth of a pale face.
        large_marks = mark_stats[1:][mark_areas >= max(8, np.median(mark_areas))]
        aspects = large_marks[:, cv2.CC_STAT_WIDTH] / large_marks[:, cv2.CC_STAT_HEIGHT]
        if not len(aspects) or ((aspects >= .2) & (aspects <= 4)).mean() < .75:
            continue
        # Lettering is many small marks, never one large dark figure.
        if mark_areas.max() > filled_area * .15 or np.any(
                (mark_stats[1:, cv2.CC_STAT_WIDTH] > w * .7) & (mark_stats[1:, cv2.CC_STAT_HEIGHT] > h * .7)):
            continue
        # Only marks with real ink are lettering; faint specks in the paper are not.
        hole_count, hole_labels = cv2.connectedComponents(holes, connectivity=8)
        inked = np.zeros(hole_count, bool)
        inked[hole_labels[ink.astype(bool)]] = True
        inked[0] = False
        holes = inked[hole_labels].astype(np.uint8)
        # Ink splits into stroke fragments and specks; the larger marks give the glyph size.
        large = mark_areas >= np.median(mark_areas)
        glyph_height = max(6., float(np.percentile(mark_stats[1:, cv2.CC_STAT_HEIGHT][large], 75)))
        if clipped:
            # Only complete lettering may move: leave a cropped line untouched.
            clearance = max(3, round(glyph_height))
            if ((x == 0 and holes[:, :clearance].any()) or
                    (y == 0 and holes[:clearance].any()) or
                    (x + w == page_w and holes[:, -clearance:].any()) or
                    (y + h == page_h and holes[-clearance:].any())):
                continue
        if not cut and _caption_box(filled):
            # Keep the original lines, including when a caption grows outside its box.
            # Also claim the box if its text has no room to grow, so the outside-text
            # pass cannot mistake its lettering for narration over the artwork.
            plans.extend(_caption_plans(image, x, y, region, filled, holes, max_scale, spill))
            taken[y:y + h, x:x + w] |= filled > 0
            continue
        # Lettering is dark up to its anti-aliased edge. A bubble with a faint line in it
        # longer than two letters and a fiftieth of the page, but little faint next to its
        # ink, is lettering on pale paper with art seen through it: nothing faint in it
        # is lettering, even where a line runs into a letter or darkens by a pixel or two.
        # Otherwise keep it with the ink it edges, unless clear darker words can
        # be separated below; the darkest fragments of drawing alone are not text.
        seeds = np.zeros(marks, np.uint8)
        seeds[1:] = mark_areas >= 3
        lettering_ink = cv2.dilate(seeds[mark_labels], _disk(3))
        faint = holes & (lettering_ink == 0)
        _, _, faint_stats, _ = cv2.connectedComponentsWithStats(faint, connectivity=8)
        if faint.sum() <= mark_areas.sum() * .2 and np.any(
                np.maximum(faint_stats[1:, cv2.CC_STAT_WIDTH], faint_stats[1:, cv2.CC_STAT_HEIGHT])
                > max(glyph_height * 2, page_h * .02)):
            holes &= lettering_ink
        if _escaped_glyph(gray, filled, holes, x, y, glyph_height):
            continue
        lines = _clear_text_lines(holes, filled)
        translucent = False
        if (lines is None and faint.sum() > mark_areas.sum() * .2
                and _outlined(gray, filled, x, y, fraction=.6)):
            # Art seen through a bubble can outweigh its lettering. Look for
            # several clear words in much darker ink, rather than enlarging the
            # faint drawing together with them.
            strong = ((crop_gray < 100) & (filled > 0)).astype(np.uint8)
            dark_lines = _clear_text_lines(strong, filled)
            if (dark_lines is not None and len(dark_lines) >= 2
                    and _upright_strokes(dark_lines, strong) >= 4):
                dark_holes = cv2.dilate(strong, _disk(1)) & (crop_gray < 180).astype(np.uint8) & filled
                dark_lines = _clear_text_lines(dark_holes, filled)
                if dark_lines is not None:
                    holes, lines, translucent = dark_holes, dark_lines, True
        if (cut or sparse) and lines is None:
            continue
        if cut and core is None and lines is not None and \
                _runs_on(gray, filled, lines, x, y, labels == labels[y:y + h, x:x + w][region > 0][0]):
            continue
        if lines is not None:
            # Specks off the text lines stay where they are.
            on_lines = np.zeros((h, 1), np.uint8)
            for line_top, line_bottom, _ in lines:
                on_lines[line_top:line_bottom] = 1
            holes = holes & on_lines
        base = filled if core is None else core
        borders, may_spill = [], False
        if lines is not None:
            if not _letters_on_paper(lines, holes, filled):
                continue
            rescued = _rescued_line_ends(lines, holes, filled, gray, x, y, _outlined(gray, filled, x, y))
            if rescued is None:
                continue
            holes, filled, lines, borders = rescued
            # Lettering is three marks at least, two of them letters as tall as their
            # line and no wider than letters, in lines of about one size; the strokes of
            # a mouth or an eye, or a scribble, are not. A shape cut out of a larger
            # white area needs three letters.
            heights = [line_bottom - line_top for line_top, line_bottom, _ in lines]
            _, _, letters, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
            tall = letters[1:, cv2.CC_STAT_HEIGHT] >= np.median(heights) * .6
            shaped = letters[1:, cv2.CC_STAT_WIDTH] <= letters[1:, cv2.CC_STAT_HEIGHT] * 2.5
            if len(letters) < 4 or (tall & shaped).sum() < (3 if cut else 2) or \
                    max(heights) > np.median(heights) * 2.5:
                continue
            # Covering the art takes surer lettering: three upright strokes as tall as
            # its tallest line, as letters have even where they touch; specks and the
            # flat strokes of closed eyes have none.
            may_spill = not clipped and _upright_strokes(lines, holes) >= 3
        if core is not None and not _one_text_block(lines, core):
            continue
        margin = max(3, round(min(w, h) * .05))
        safe = cv2.erode(base, _disk(margin), borderValue=0)
        # The lettering keeps its anti-aliased edges; everything else becomes paper.
        lettering = cv2.dilate(holes, _disk(3)) & filled
        passages = _diagonal_passages(holes, filled) if lines is not None else None
        scale, pieces = _layout(holes, lines, lettering, filled, safe, max_scale, 3,
                                centered=True, passages=passages)
        # A joined balloon with sideways-separated passages can reflow into one
        # broad line across both lobes. If even the separated fit barely grows,
        # keep the original lettering rather than spilling over the panel art.
        if lines is not None and spill and scale < 1.2:
            blocks = _text_blocks(lines)
            if any(lines[start][0] - lines[start - 1][1] <= lines[start - 1][1] - lines[start - 1][0]
                   for start, _ in blocks[1:]):
                continue
        # As a last resort, lines of words still grow to the chosen size: their best layout
        # in the bubble is magnified about its middle and spills past the bubble's edge
        # (see _spilled). Only text read as lines of words may cover the art.
        spills = spill and not translucent and scale < max_scale and lines is not None and may_spill
        if not spills and scale < 1.05:
            continue
        paper = np.median(image[y:y + h, x:x + w][region.astype(bool)], axis=0).astype(np.uint8)
        plans.append(dict(x=x, y=y, filled=filled, lettering=lettering, borders=borders, paper=paper,
                          fit=(scale, pieces), spill=spills, glyph_height=glyph_height,
                          blocks=[(lines[start][0], lines[stop - 1][1]) for start, stop in _text_blocks(lines)]
                                 if lines is not None else None, passages=passages))
        if translucent:
            # The lettering's old location is restored locally, including the
            # pale art beneath it, instead of being painted solid white.
            background = cv2.inpaint(image[y:y + h, x:x + w], lettering, 3, cv2.INPAINT_TELEA)
            plans[-1].update(erase=(lettering.astype(bool), background), background=background)
        taken[y:y + h, x:x + w] |= filled > 0
    if not (cancelled is not None and cancelled()):
        plans.extend(_dark_bubble_plans(image, gray, taken, max_scale, cancelled))
    if (toned or outside) and not (cancelled is not None and cancelled()):
        plans.extend(_toned_plans(image, gray, taken, max_scale, cancelled, toned=toned, outside=outside))
    # Spilled text may cover art, never another bubble or another spill. One that would
    # spills less, down to the size that fits in its bubble: then it stays in its bubble,
    # or the bubble is left as it is when it had no room there.
    owner = taken.copy()
    for plan in plans:
        h, w = plan['filled'].shape
        owner[plan['y']:plan['y'] + h, plan['x']:plan['x'] + w] |= plan['filled'] > 0
    spread = np.zeros(gray.shape, bool)
    kept = []
    for plan in plans:
        fit, pieces = plan['fit']
        plan['scale'] = None
        target = max_scale
        while plan['spill'] and target > max(fit, 1.) + .02:
            spilled = _spilled(pieces, fit, target, plan['x'], plan['y'], gray.shape,
                               plan.get('blocks'), plan.get('passages'))
            if spilled is None:
                target -= .125
                continue
            inks = _scaled_pieces(image, plan['x'], plan['y'], plan['lettering'], plan['paper'],
                                  spilled, target, passages=plan.get('passages'))
            if not inks:
                break
            top, left, backing = _spill_backing(inks, plan['filled'], plan['x'], plan['y'],
                                                plan['glyph_height'] * target, gray.shape)
            area = (slice(top, top + backing.shape[0]), slice(left, left + backing.shape[1]))
            if not (owner[area][backing].any() or spread[area][backing].any()):
                spread[area][backing] = True
                plan.update(scale=target, inks=inks, backing=(top, left, backing))
                break
            target -= .125
        if plan['scale'] is None:
            if fit < 1.05:
                continue
            plan['scale'], plan['backing'] = fit, None
            plan['inks'] = _scaled_pieces(image, plan['x'], plan['y'], plan['lettering'], plan['paper'],
                                          pieces, fit, soft='erase' in plan, background=plan.get('background'),
                                          passages=plan.get('passages'))
        kept.append(plan)
    # Paint: every bubble's old lettering goes first, then paper behind spilled text, then
    # all the new lettering, so no bubble paints over another's.
    result = image.copy()
    for plan in kept:
        h, w = plan['filled'].shape
        view = result[plan['y']:plan['y'] + h, plan['x']:plan['x'] + w]
        if 'erase' in plan:
            # Lettering on tone gives way to the tone round it.
            hole, tone = plan['erase']
            view[hole] = tone[hole]
            continue
        view[plan['lettering'].astype(bool)] = plan['paper']
        for rows, columns, row in plan['borders']:
            result[rows, columns] = image[row, columns]
    for plan in kept:
        if plan['backing'] is not None:
            top, left, backing = plan['backing']
            result[top:top + backing.shape[0], left:left + backing.shape[1]][backing] = plan['paper']
    for plan in kept:
        for ink_y, ink_x, scaled, scaled_mask in plan['inks']:
            area_view = result[ink_y:ink_y + scaled.shape[0], ink_x:ink_x + scaled.shape[1]]
            if 'erase' in plan:
                # Lettering on tone lands whole, its white edge over the tone.
                cover = scaled_mask[:, :, None]
                area_view[:] = (area_view * (1 - cover) + scaled * cover).round().astype(np.uint8)
            elif plan.get('light_ink'):
                np.maximum(area_view, scaled, out=area_view, where=scaled_mask[:, :, None])
            else:
                # Darken blend: only the ink lands, the paper stays the bubble's own colour.
                np.minimum(area_view, scaled, out=area_view, where=scaled_mask[:, :, None])
    changed = [Bubble(plan['x'], plan['y'], plan['filled'].shape[1], plan['filled'].shape[0], round(plan['scale'], 3))
               for plan in kept]
    return result, changed


def enlarge_file(source, destination, max_scale=1.5, cancelled=None, toned=True, spill=True, *, outside=False):
    """Reads source, writes the enlarged page as PNG; returns the bubbles changed."""
    image = read_image(source)
    result, changed = enlarge_bubble_text(image, max_scale, cancelled, toned, spill, outside=outside)
    write_png(destination, result)
    return changed
