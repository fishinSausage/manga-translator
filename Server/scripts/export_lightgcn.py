"""Export a trained LightGCN run's title embeddings for the catalog API.

The API has no torch, so this writes the final title embeddings (item_final,
the mean of layers 0..K) and the layer-0 title embeddings (item_embedding) as
raw little-endian float32 rows, and the AniList title IDs of those rows as JSON. Run it with a Python that has torch, such as
the client's runtime:

    ..\\Client\\runtime\\python.exe scripts/export_lightgcn.py
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recommendations import LAYER0_FILE, MODEL_DIRECTORY, ROWS_FILE, TITLES_FILE

RUN = MODEL_DIRECTORY / 'lambda0.001_layers3.pth'


def export(run, directory):
    import torch

    # weights_only refuses pickled code; the run holds only tensors and numbers.
    saved = torch.load(run, map_location='cpu', weights_only=True)
    rows = saved['item_final'].to(torch.float32).contiguous()
    layer0 = saved['item_embedding'].to(torch.float32).contiguous()
    ids = [int(value) for value in saved['item_ids']]
    if rows.dim() != 2 or rows.shape[0] != len(ids) or layer0.shape != rows.shape or len(set(ids)) != len(ids):
        raise ValueError('item_final, item_embedding and item_ids do not match')
    meta = dict(source=run.name, layers=int(saved['layers']), regularization=float(saved['lambda']),
                dimensions=int(rows.shape[1]), item_ids=ids)
    files = [(ROWS_FILE, rows.numpy().astype('<f4').tobytes()),
             (LAYER0_FILE, layer0.numpy().astype('<f4').tobytes()),
             (TITLES_FILE, json.dumps(meta).encode())]
    for name, content in files:
        path = Path(directory) / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_bytes(content)
        os.replace(temporary, path)
    return len(ids), int(rows.shape[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=MODEL_DIRECTORY)
    args = parser.parse_args(argv)
    titles, dimensions = export(args.run, args.output)
    print(f'Exported {titles} titles x {dimensions} dimensions to {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
