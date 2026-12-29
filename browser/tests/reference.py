"""The cells of all examples after 20 steps in Studio on the desktop, for check.mjs: python browser/tests/reference.py OUT.json"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from lgca.model import build_model
from lgca.studio import documents, gallery
from lgca.studio.frames import channel_counts


def number(text):
    """As JavaScript writes it: 2.0 is 2."""
    return int(float(text)) if float(text).is_integer() else float(text)


found, assets = {}, documents.AssetStore()
for entry in gallery.gallery():
    document = json.loads(json.dumps(gallery.document(entry["id"], assets)), parse_float=number)
    spec, _ = documents.spec_from_document(document, assets)
    model = build_model(spec, backend="fast")
    for _ in range(20):
        model.step()
    found[entry["id"]] = hashlib.sha256(np.asarray(channel_counts(model.lgca), dtype="<u4").tobytes()).hexdigest()[:16]
Path(sys.argv[1]).write_text(json.dumps(found, indent=1))
