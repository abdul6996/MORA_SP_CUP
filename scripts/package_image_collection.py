"""Verify and package a new noisy-image collection without assuming its IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from PIL import Image

from common import sha256, write_json
from denoise import output_name


def package_collection(noise_dir: Path, denoised_dir: Path, inference_manifest: Path,
                       checkpoint: Path, output_dir: Path, expected_count: int | None = None,
                       expected_size: tuple[int, int] | None = None) -> Path:
    if not noise_dir.is_dir() or not denoised_dir.is_dir():
        raise ValueError('Both input and denoised image folders must exist')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    inputs = sorted(p for p in noise_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not inputs:
        raise ValueError('No supported noisy images found')
    if expected_count is not None and len(inputs) != expected_count:
        raise ValueError(f'Expected {expected_count} noisy images; found {len(inputs)}')
    names = [output_name(p) for p in inputs]
    if len({n.lower() for n in names}) != len(names):
        raise ValueError('Input names map to duplicate output names')
    expected = set(names)
    found = {p.name for p in denoised_dir.iterdir() if p.is_file()}
    if found != expected:
        raise ValueError(f'Output names differ: missing={sorted(expected-found)}, extra={sorted(found-expected)}')
    manifest = json.loads(inference_manifest.read_text(encoding='utf-8'))
    if manifest.get('method') != 'neural' or manifest.get('checkpoint_sha256') != sha256(checkpoint):
        raise ValueError('Inference manifest uses a different method or checkpoint')
    recorded = {r['input']: r for r in manifest['images']}
    if set(recorded) != {p.name for p in inputs} or len(manifest['images']) != len(inputs):
        raise ValueError('Manifest input list does not match noisy images')
    rows = []
    for source, name in zip(inputs, names):
        destination = denoised_dir / name
        record = recorded[source.name]
        if record['output'] != name or record['sha256'] != sha256(destination):
            raise ValueError(f'Inference manifest mismatch: {name}')
        with Image.open(source) as noisy:
            input_size = noisy.size
            noisy.verify()
        with Image.open(destination) as image:
            if image.format != 'PNG' or image.mode != 'RGB' or image.size != input_size:
                raise ValueError(f'{name}: require RGB PNG with unchanged dimensions')
            if expected_size is not None and image.size != expected_size:
                raise ValueError(f'{name}: expected {expected_size}, found {image.size}')
            image.verify()
        rows.append(dict(input=source.name, output=name, width=input_size[0], height=input_size[1],
                         input_sha256=sha256(source), output_sha256=record['sha256'],
                         output_bytes=destination.stat().st_size))
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / 'VISION_HUNTERS.zip'
    if archive.exists():
        raise FileExistsError(f'{archive} already exists; use a fresh output folder')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for row in rows:
            bundle.write(denoised_dir / row['output'], arcname=row['output'])
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist()) != expected or bundle.testzip() is not None:
            raise ValueError('ZIP verification failed')
        for row in rows:
            import hashlib
            if hashlib.sha256(bundle.read(row['output'])).hexdigest() != row['output_sha256']:
                raise ValueError(f'ZIP differs from verified image: {row["output"]}')
    summary = dict(count=len(rows), checkpoint_sha256=sha256(checkpoint),
                   inference_manifest_sha256=sha256(inference_manifest),
                   zip_sha256=sha256(archive), images=rows)
    write_json(output_dir / 'package_manifest.json', summary)
    lines = ['# Verified denoised image list', '',
             f'{len(rows)} images; checkpoint SHA-256: `{summary["checkpoint_sha256"]}`.', '',
             '| Noisy input | Output | Size | SHA-256 |', '|---|---|---|---|']
    for row in rows:
        lines.append(f'| {row["input"]} | {row["output"]} | {row["width"]} × {row["height"]} | `{row["output_sha256"]}` |')
    lines += ['', f'ZIP SHA-256: `{summary["zip_sha256"]}`.',
              'The archive contains only the denoised PNGs, at its root.', '']
    (output_dir / 'IMAGE_LIST.md').write_text('\n'.join(lines), encoding='utf-8')
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--noise-dir', required=True, type=Path)
    parser.add_argument('--denoised-dir', required=True, type=Path)
    parser.add_argument('--inference-manifest', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--expected-count', type=int)
    parser.add_argument('--expected-size', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'))
    args = parser.parse_args()
    if args.expected_count is not None and args.expected_count <= 0:
        parser.error('--expected-count must be positive')
    if args.expected_size and any(x <= 0 for x in args.expected_size):
        parser.error('--expected-size dimensions must be positive')
    archive = package_collection(args.noise_dir, args.denoised_dir, args.inference_manifest,
                                 args.checkpoint, args.output_dir, args.expected_count,
                                 tuple(args.expected_size) if args.expected_size else None)
    print(f'Verified and packaged {archive}', flush=True)


if __name__ == '__main__':
    main()
