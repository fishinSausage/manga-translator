"""Personalized ranking from exported LightGCN and BIPN title tensors (no torch)."""
from array import array
import bisect
import heapq
import json
import math
from pathlib import Path
import sys
import threading

MODEL_DIRECTORY = Path(__file__).parent / 'Collaborative Filtering' / 'LightGCN'
ROWS_FILE = 'item_final.f32'          # final title embeddings: mean of layers 0..K
LAYER0_FILE = 'item_embedding.f32'    # learned layer-0 title embeddings
TITLES_FILE = 'item_final.json'
# Share of the final-embedding direction in a profile; the rest is the layer-0
# direction. Chosen on the validation split; see README.md#lightgcn-recommendations.
FINAL_WEIGHT = 0.5


def _rows(path, count, size):
    values = array('f')
    values.frombytes(path.read_bytes())
    if sys.byteorder == 'big':
        values.byteswap()
    if size < 1 or len(values) != count * size:
        raise ValueError('The model export %s is incomplete; run its export script again' % path.name)
    return [values[start:start + size] for start in range(0, len(values), size)]


def _direction(rows):
    mean = [math.fsum(column) / len(rows) for column in zip(*rows)]
    length = math.hypot(*mean)
    return [value / length for value in mean] if length else mean


class TitleEmbeddings:
    """The trained run's final title embeddings, keyed by AniList media ID."""

    def __init__(self, directory):
        directory = Path(directory)
        meta = json.loads((directory / TITLES_FILE).read_text(encoding='utf-8'))
        ids, size = meta['item_ids'], meta['dimensions']
        if len(set(ids)) != len(ids):
            raise ValueError('The LightGCN export repeats a title')
        self.source = meta.get('source')
        self.rows = _rows(directory / ROWS_FILE, len(ids), size)
        self.layer0 = _rows(directory / LAYER0_FILE, len(ids), size)
        self.ids = ids
        self.index = {media_id: row for row, media_id in enumerate(ids)}

    def rank(self, liked, seen, count):
        """Up to count unseen media IDs, best first; [] when no liked title is in the model.

        App profiles are not in the training graph. A trained user's embedding averages
        its own layer-0 vector with propagated title vectors, so a profile combines the
        directions of its liked titles' mean final and mean layer-0 embeddings. Titles
        are scored by the same dot product LightGCN uses for trained users.
        """
        known = [self.index[media_id] for media_id in liked if media_id in self.index]
        if not known:
            return []
        final = _direction([self.rows[row] for row in known])
        layer0 = _direction([self.layer0[row] for row in known])
        profile = [FINAL_WEIGHT * a + (1 - FINAL_WEIGHT) * b for a, b in zip(final, layer0)]
        skip = {self.index[media_id] for media_id in seen if media_id in self.index}
        scores = [math.sumprod(row, profile) for row in self.rows]
        best = heapq.nlargest(count, (row for row in range(len(scores)) if row not in skip),
                              key=scores.__getitem__)
        return [self.ids[row] for row in best]


_loaded = {}
_lock = threading.Lock()


def load_embeddings(directory=MODEL_DIRECTORY):
    """The export in directory, read once; None while it has not been exported."""
    key = str(Path(directory).resolve())
    with _lock:
        if key not in _loaded:
            if not (Path(directory) / TITLES_FILE).is_file():
                return None
            _loaded[key] = TitleEmbeddings(directory)
        return _loaded[key]


# ---- BIPN (top 3 behaviors) ---------------------------------------------------------------
BIPN_DIRECTORY = Path(__file__).parent / 'Collaborative Filtering' / 'BIPN'
BIPN_META = 'bipn.json'
BIPN_SCORING = 'item_scoring.f32'          # per title: global-graph final | global final + like-graph final
BIPN_LAYER0 = 'item_layer0.f32'            # learned layer-0 title embeddings
BIPN_GLOBAL1 = 'item_global_layer1.f32'    # titles' first propagation layer on the all-behavior graph
BIPN_LIKE1 = 'item_like_layer1.f32'        # titles' first propagation layer on the like graph
BIPN_GATE = 'gate.f32'                     # RZ weight, U weight, then the like behavior vector
STATUS_BEHAVIOR = {'PLANNING': 'planning', 'CURRENT': 'current', 'PAUSED': 'paused',
                   'COMPLETED': 'completed', 'REPEATING': 'repeating', 'DROPPED': 'dropped'}
DISLIKE_MAX = 40   # a scored title that is not a like: dislike up to 40, neutral above
DAY = 86400.0


def high_progress(rows, cutoff):
    """Read titles whose progress percentile among the profile's read titles is at least cutoff."""
    read = sorted(row['progress'] for row in rows.values() if row['progress'] > 0)
    def rank(progress):   # share of read titles with less progress, ties counted half
        return (bisect.bisect_left(read, progress) + bisect.bisect_right(read, progress)) / 2 / len(read)
    return {media_id for media_id, row in rows.items() if row['progress'] > 0 and rank(row['progress']) >= cutoff}


def engaged_span(rows, cutoff):
    """Titles (not planned) edited for at least cutoff days after they were added."""
    return {media_id for media_id, row in rows.items()
            if row['status'] not in (None, 'planning') and row['updated'] > 0 and row['created'] > 0
            and (row['updated'] - row['created']) / DAY >= cutoff - 1e-9}


def silent_drop(rows, cutoff):
    """Titles still being read but untouched for at least cutoff days before the profile's latest edit."""
    latest = max(row['updated'] for row in rows.values())
    return {media_id for media_id, row in rows.items()
            if row['status'] == 'current' and row['updated'] > 0 and (latest - row['updated']) / DAY >= cutoff - 1e-9}


DERIVED = {'high_progress': high_progress, 'engaged_span': engaged_span, 'silent_drop': silent_drop}


class BIPNModel:
    """The trained BIPN run's title-side tensors, keyed by AniList media ID.

    Behaviors follow the training conversion (BIPN/data_process.py). App profiles are not in
    the training graph, so a profile is folded in: its layer-0 vector is zero and its graph
    vectors are propagated from its titles with the trained title vectors and degrees.
    """

    def __init__(self, directory):
        directory = Path(directory)
        meta = json.loads((directory / BIPN_META).read_text(encoding='utf-8'))
        ids, size = meta['item_ids'], meta['dimensions']
        if len(set(ids)) != len(ids):
            raise ValueError('The BIPN export repeats a title')
        unknown = set(meta['derived']) - set(DERIVED)
        if unknown:
            raise ValueError('The BIPN export uses behaviors this server does not compute: %s' % sorted(unknown))
        self.source, self.ids, self.size = meta.get('source'), ids, size
        self.derived = meta['derived']            # {name: cut-off}
        self.index = {media_id: row for row, media_id in enumerate(ids)}
        self.scoring = _rows(directory / BIPN_SCORING, len(ids), 2 * size)
        self.layer0 = _rows(directory / BIPN_LAYER0, len(ids), size)
        self.global1 = _rows(directory / BIPN_GLOBAL1, len(ids), size)
        self.like1 = _rows(directory / BIPN_LIKE1, len(ids), size)
        self.global_degree, self.like_degree = meta['global_degree'], meta['like_degree']
        if len(self.global_degree) != len(ids) or len(self.like_degree) != len(ids):
            raise ValueError('The BIPN export degrees do not match its titles')
        width = 2 * size + meta['behavior_count']
        gate = _rows(directory / BIPN_GATE, 3 * size + 1, width)
        self.rz, self.u = gate[:2 * size], gate[2 * size:3 * size]
        self.like_behavior = list(gate[3 * size][:meta['behavior_count']])

    def behaviors(self, activity):
        """{media_id: set of behaviors} of a profile's rows, by the training conversion's rules.

        activity: dicts with media_id, status, score_100, score_available, scaled_like,
        progress, updated_at and created_at, one per listed title.
        """
        rows = {}
        for row in activity:
            score = row['score_100'] or 0
            if row['scaled_like'] == 1:
                rating = 'like'
            elif row['score_available'] == 1 and score > 0:
                rating = 'dislike' if score <= DISLIKE_MAX else 'neutral'
            else:
                rating = None
            rows[row['media_id']] = dict(status=STATUS_BEHAVIOR.get(row['status']), rating=rating,
                                         progress=row['progress'] or 0, updated=row['updated_at'] or 0,
                                         created=row['created_at'] or 0)
        found = {media_id: {value for value in (row['status'], row['rating']) if value} for media_id, row in rows.items()}
        if rows:
            for name, cutoff in self.derived.items():
                for media_id in DERIVED[name](rows, cutoff):
                    found[media_id].add(name)
        return found

    def _gate(self, user, title):
        """BIPN's agg_info: the user's gated message from one liked title."""
        x = user + title + self.like_behavior
        rz = [1 / (1 + math.exp(-max(-60.0, min(60.0, math.sumprod(weights, x))))) for weights in self.rz]
        r, z = rz[:self.size], rz[self.size:]
        y = [a * b for a, b in zip(r, user)] + title + self.like_behavior
        return [gate * math.tanh(math.sumprod(weights, y)) for gate, weights in zip(z, self.u)]

    def rank(self, activity, count):
        """Up to count unlisted media IDs, best first; [] when no listed title is in the model."""
        found = self.behaviors(activity)
        titles = sorted(self.index[media_id] for media_id, names in found.items() if names and media_id in self.index)
        if not titles:
            return []
        likes = sorted(self.index[media_id] for media_id, names in found.items() if 'like' in names and media_id in self.index)
        size = self.size
        # Global graph, layer-0 user vector 0: E = E1/2 + E2/3 over the profile's titles.
        user = [0.0] * size
        for row in titles:
            # The profile's own edge joins each title: its training degree + 1.
            weight = 1 / math.sqrt(len(titles) * (self.global_degree[row] + 1))
            for k, (a, b) in enumerate(zip(self.layer0[row], self.global1[row])):
                user[k] += weight * (a / 2 + b / 3)
        general = [2 * value for value in user]   # user vector + like-graph vector, which starts from it
        point = [0.0] * size
        for row in likes:
            weight = 1 / math.sqrt(len(likes) * (self.like_degree[row] + 1))
            final = list(self.scoring[row][:size])
            for k, (a, b) in enumerate(zip(final, self.like1[row])):
                general[k] += weight * (a / 2 + b / 3)
            for k, value in enumerate(self._gate(user, final)):
                point[k] += value
        if likes:
            mix = 1 / len(likes)
            profile = [(1 - mix) * value for value in point] + [mix * value for value in general]
        else:   # no likes: BIPN's mix leaves only the general part
            profile = [0.0] * size + general
        skip = {self.index[row['media_id']] for row in activity if row['media_id'] in self.index}
        scores = [math.sumprod(row, profile) for row in self.scoring]
        best = heapq.nlargest(count, (row for row in range(len(scores)) if row not in skip), key=scores.__getitem__)
        return [self.ids[row] for row in best]


# ---- a trained user's own ranking ---------------------------------------------------------
# The demo profile is served the sample AniList user's ranking from the trained model itself,
# not a fold-in. export_lightgcn.py / export_bipn.py --user write it next to the title files.
TRAINED_USER_FILE = 'trained_user.json'
TRAINED_COUNT = 300   # enough titles to fill a shelf after the profile's own titles are removed


def load_trained_ranking(directory):
    """The trained user's AniList title IDs, best first, read once; None while not exported."""
    key = 'trained:' + str(Path(directory).resolve())
    with _lock:
        if key not in _loaded:
            path = Path(directory) / TRAINED_USER_FILE
            if not path.is_file():
                return None
            ranking = [int(value) for value in json.loads(path.read_text(encoding='utf-8'))['ranking']]
            if not ranking or len(set(ranking)) != len(ranking):
                raise ValueError('%s has an empty or repeated ranking' % path)
            _loaded[key] = ranking
        return _loaded[key]


def load_bipn(directory=BIPN_DIRECTORY):
    """The BIPN export in directory, read once; None while it has not been exported."""
    key = 'bipn:' + str(Path(directory).resolve())
    with _lock:
        if key not in _loaded:
            if not (Path(directory) / BIPN_META).is_file():
                return None
            _loaded[key] = BIPNModel(directory)
        return _loaded[key]
