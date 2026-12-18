"""Export the trained BIPN top 3 run's title tensors for the catalog API.

The API has no torch, so this rebuilds the run's two training graphs from train.csv with
the conversion rules it was trained with (Collaborative Filtering/BIPN/data_process.py),
propagates the learned embeddings as the model does, and writes what a new profile needs:
raw little-endian float32 rows per title plus the AniList title IDs and degrees as JSON.
train.csv is only read. Run it with a Python that has torch, numpy and scipy, such as the
client's runtime:

    ..\\Client\\runtime\\python.exe scripts/export_bipn.py --train <AniList split>\\train.csv --user <AniList user ID>

--user also writes that trained AniList user's own ranking (their learned user vector, not a
fold-in), which the API serves to demo profiles.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommendations import (BIPN_DIRECTORY, BIPN_GATE, BIPN_GLOBAL1, BIPN_LAYER0, BIPN_LIKE1, BIPN_META,
                             BIPN_SCORING, DERIVED, TRAINED_COUNT, TRAINED_USER_FILE)

RUN = BIPN_DIRECTORY / 'all9_top3_full_b0.3_l2_0.001.pth'
RESULT = BIPN_DIRECTORY / 'all9_top3_full_b0.3_l2_0.001_result.json'
# The run's derived behaviors and cut-offs (data_process.py --extra ... --cutoff 0.1 17 180).
CUTOFFS = {'high_progress': 0.1, 'engaged_span': 17, 'silent_drop': 180}
LAYERS = 2   # --layers 2 --graph paper: E0 + E1/2 + E2/3


def export(run, result, train, directory, user=None):
    import numpy as np
    import scipy.sparse as sp
    import torch

    sys.path.insert(0, str(BIPN_DIRECTORY))
    import data_process as dp

    behaviors = ast.literal_eval(json.loads(Path(result).read_text(encoding='utf-8'))['settings']['behaviors'])
    extras = [name for name in behaviors if name not in dp.BEHAVIORS]
    if behaviors != dp.BEHAVIORS[:-1] + extras + [dp.TARGET] or extras != list(CUTOFFS):
        raise ValueError('The run uses behaviors %s; this export knows %s' % (behaviors, list(CUTOFFS)))
    if set(extras) - set(DERIVED):
        raise ValueError('The API cannot compute %s' % sorted(set(extras) - set(DERIVED)))
    users, _titles, _notes, info = dp.read_train(str(train))
    user_ids = sorted(users)
    title_ids = sorted({t for u in user_ids for t in users[u]})
    new_user = {u: i + 1 for i, u in enumerate(user_ids)}
    new_title = {t: i + 1 for i, t in enumerate(title_ids)}
    n_users, n_titles = len(user_ids), len(title_ids)

    # The run's graphs: every behavior's (user, title) pairs, and the like pairs.
    every, liked = set(), set()
    for u in user_ids:
        rows = users[u]
        for name in extras:
            every.update((new_user[u], new_title[t]) for t in dp.DERIVED[name](rows, CUTOFFS[name], info))
        for t, row in rows.items():
            for value in row[:2]:
                if value in behaviors and value not in extras:
                    every.add((new_user[u], new_title[t]))
                    if value == dp.TARGET:
                        liked.add((new_user[u], new_title[t]))

    def normalized(pairs):
        rows, cols = zip(*pairs)
        matrix = sp.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), (n_users + 1, n_titles + 1)).tocsr()
        user_degree = np.asarray(matrix.sum(1)).ravel() + 1e-7
        title_degree = np.asarray(matrix.sum(0)).ravel() + 1e-7
        return (sp.diags(user_degree ** -0.5) @ matrix @ sp.diags(title_degree ** -0.5)).tocsr(), title_degree

    def propagate(graph, users_in, titles_in):
        user1, title1 = graph @ titles_in, graph.T @ users_in
        user2, title2 = graph @ title1, graph.T @ user1
        return users_in + user1 / 2 + user2 / 3, titles_in + title1 / 2 + title2 / 3, title1

    # weights_only refuses pickled code; the run holds only tensors.
    state = torch.load(run, map_location='cpu', weights_only=True)
    user0 = state['user_embedding.weight'].numpy().astype(np.float64)
    title0 = state['item_embedding.weight'].numpy().astype(np.float64)
    if user0.shape[0] != n_users + 1 or title0.shape[0] != n_titles + 1:
        raise ValueError('The run has %d users and %d titles; %s gives %d and %d'
                         % (user0.shape[0] - 1, title0.shape[0] - 1, train, n_users, n_titles))
    if state['bhv_embs'].shape[0] != len(behaviors):
        raise ValueError('The run has %d behaviors, not %d' % (state['bhv_embs'].shape[0], len(behaviors)))
    global_graph, global_degree = normalized(every)
    like_graph, like_degree = normalized(liked)
    user_global, title_global, title_global1 = propagate(global_graph, user0, title0)
    # As BIPN.full_predict: the like graph propagates the global graph's output.
    user_like, title_like, title_like1 = propagate(like_graph, user_global, title_global)

    size = title0.shape[1]
    width = 2 * size + len(behaviors)
    like_row = np.zeros((1, width))
    like_row[0, :len(behaviors)] = state['bhv_embs'].numpy()[-1]
    gate = np.concatenate([state['RZ.weight'].numpy(), state['U.weight'].numpy(), like_row])
    if gate.shape != (3 * size + 1, width):
        raise ValueError('Unexpected RZ/U weight shapes %s' % (gate.shape,))
    meta = dict(source=Path(run).name, behaviors=behaviors, derived=CUTOFFS, layers=LAYERS, dimensions=size,
                behavior_count=len(behaviors), item_ids=title_ids,
                global_degree=[round(float(value)) for value in global_degree[1:]],
                like_degree=[round(float(value)) for value in like_degree[1:]])
    scoring = np.concatenate([title_global, title_global + title_like], 1)
    files = ((BIPN_SCORING, scoring[1:]),
             (BIPN_LAYER0, title0[1:]), (BIPN_GLOBAL1, title_global1[1:]), (BIPN_LIKE1, title_like1[1:]),
             (BIPN_GATE, gate))
    extra = []
    if user is not None:
        if user not in new_user:
            raise ValueError(f'AniList user {user} is not in {train}')
        number = new_user[user]
        likes = sorted(title for owner, title in liked if owner == number)
        # As BIPN.full_predict for a trained user: the like gate over their liked titles, mixed
        # with their propagated vectors on both graphs.
        point = np.zeros(size)
        if likes:
            mine, behavior = user_global[number], state['bhv_embs'].numpy().astype(np.float64)[-1]
            rows = np.tile(mine, (len(likes), 1)), title_global[likes], np.tile(behavior, (len(likes), 1))
            rz = 1 / (1 + np.exp(-(np.concatenate(rows, 1) @ state['RZ.weight'].numpy().T)))
            candidate = np.tanh(np.concatenate([rz[:, :size] * rows[0], rows[1], rows[2]], 1)
                                @ state['U.weight'].numpy().T)
            point = (rz[:, size:] * candidate).sum(0)
        share = 1 / (len(likes) + 1e-8)
        vector = np.concatenate([(1 - share) * point, share * (user_global[number] + user_like[number])])
        order = np.argsort(-(scoring[1:] @ vector), kind='stable')[:TRAINED_COUNT]
        extra.append((TRAINED_USER_FILE, json.dumps(dict(source=Path(run).name, anilist_user=user,
                                                         ranking=[title_ids[k] for k in order])).encode()))
    for name, content in [(name, values.astype('<f4').tobytes()) for name, values in files] + [
            (BIPN_META, json.dumps(meta).encode())] + extra:
        path = Path(directory) / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_bytes(content)
        os.replace(temporary, path)
    return n_titles, size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train', type=Path, required=True, help='the train.csv the run was trained on')
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--result', type=Path, default=RESULT)
    parser.add_argument('--output', type=Path, default=BIPN_DIRECTORY)
    parser.add_argument('--user', type=int, help="also write this trained AniList user's ranking")
    args = parser.parse_args(argv)
    titles, dimensions = export(args.run, args.result, args.train, args.output, args.user)
    print(f'Exported {titles} titles x {dimensions} dimensions to {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
