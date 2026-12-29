"""Check competition-day packaging for new IDs and tampered outputs."""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import sha256
from package_image_collection import package_collection


def test_packages_new_ids_and_rejects_modified_prediction(tmp_path):
    noisy = tmp_path / 'noisy'; noisy.mkdir()
    denoised = tmp_path / 'denoised'; denoised.mkdir()
    checkpoint = tmp_path / 'model.pt'; checkpoint.write_bytes(b'fixture weights')
    rows = []
    for image_id in ['481', '482']:
        source = noisy / f'{image_id}_noise.png'
        output = denoised / f'{image_id}.png'
        Image.fromarray(np.full((8, 8, 3), int(image_id)-400, np.uint8)).save(source)
        Image.fromarray(np.full((8, 8, 3), int(image_id)-401, np.uint8)).save(output)
        rows.append(dict(input=source.name, output=output.name, sha256=sha256(output)))
    manifest = tmp_path / 'inference.json'
    manifest.write_text(json.dumps(dict(method='neural', checkpoint_sha256=sha256(checkpoint), images=rows)))
    archive = package_collection(noisy, denoised, manifest, checkpoint, tmp_path/'package', 2, (8, 8))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.namelist() == ['481.png', '482.png']
    assert '482.png' in (tmp_path/'package'/'IMAGE_LIST.md').read_text()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(denoised/'482.png')
    with pytest.raises(ValueError, match='manifest mismatch'):
        package_collection(noisy, denoised, manifest, checkpoint, tmp_path/'second', 2, (8, 8))
