"""Materialize the pinned Replogle inputs listed in data/raw/manifest.json."""
import gzip
import json
from pathlib import Path
import shutil

import requests
import zstandard as zstd

from ocoot.runtime import exclusive_run, file_sha256

RAW = Path(__file__).resolve().parents[1] / 'data/raw'


def verified(path, asset):
    return (path.is_file() and path.stat().st_size == asset['bytes']
            and file_sha256(path) == asset['sha256'])


def download(asset, partial):
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={offset}-'} if 0 < offset < asset['bytes'] else {}
    with requests.get(asset['url'], headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        append = bool(headers) and response.status_code == 206
        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
            raise ValueError(f"Unexpected range for {asset['name']}")
        with partial.open('ab' if append else 'wb') as stream:
            for block in response.iter_content(8 << 20):
                stream.write(block)


def materialize(asset):
    name = asset['name']
    path = RAW / name
    if verified(path, asset):
        print(f'Verified {name}: {asset["sha256"]}', flush=True)
        return

    partial = path.with_suffix(path.suffix + '.tmp')
    if name == 'hgnc_complete_set.tsv':
        with gzip.open(RAW / f'{name}.gz', 'rb') as source, partial.open('wb') as output:
            shutil.copyfileobj(source, output, length=8 << 20)
    elif name == 'replogle.h5ad':
        with (RAW / f'{name}.zst').open('rb') as source, partial.open('wb') as output:
            zstd.ZstdDecompressor().copy_stream(source, output)
    else:
        download(asset, partial)

    if not verified(partial, asset):
        if partial.stat().st_size >= asset['bytes']:
            partial.unlink()
        raise ValueError(f'Size or SHA256 mismatch for {name}')
    partial.replace(path)
    print(f'Verified {name}: {asset["sha256"]}', flush=True)


def main():
    assets = json.loads((RAW / 'manifest.json').read_text())
    with exclusive_run(RAW, 'download'):
        for asset in assets:
            materialize(asset)


if __name__ == '__main__':
    main()
