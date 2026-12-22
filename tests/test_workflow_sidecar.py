import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def node_class(monkeypatch, tmp_path):
    def stub(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "folder_paths",
        get_output_directory=lambda: str(tmp_path),
        get_save_image_path=lambda prefix, output, *_: (output, prefix, 1, "", prefix),
    )
    # The node imports these only for metadata capture, which this test turns off.
    package = ModuleType("image_metadata_extension_modules")
    package.__path__ = [str(ROOT / "modules")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("hook", "capture", "trace"):
        stub(f"{package.__name__}.{name}", Capture=SimpleNamespace(), Trace=SimpleNamespace())
        setattr(package, name, sys.modules[f"{package.__name__}.{name}"])

    module = importlib.import_module(f"{package.__name__}.nodes.node")
    yield module.SaveImageWithMetaData
    for name in [key for key in sys.modules if key.startswith(package.__name__)]:
        monkeypatch.delitem(sys.modules, name)


def test_json_sidecar_is_the_workflow_document(node_class, tmp_path):
    workflow = {
        "id": "graph",
        "nodes": [{"id": 1}],
        "links": [],
        "extensions": {"seed_widgets": {"1": 0}},
        "version": 0.4,
    }

    node_class().save_images(
        np.zeros((1, 8, 8, 3), dtype=np.float32),
        filename_prefix="image",
        extra_pnginfo={"workflow": workflow},
        output_format="png_with_json",
        metadata_scope="workflow_only",
    )

    (sidecar,) = tmp_path.glob("*.json")
    assert json.loads(sidecar.read_text(encoding="utf-8")) == workflow
