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
        stub(f"{package.__name__}.{name}", Capture=SimpleNamespace(gen_parameters_str=lambda _: ""), Trace=SimpleNamespace())
        setattr(package, name, sys.modules[f"{package.__name__}.{name}"])

    module = importlib.import_module(f"{package.__name__}.nodes.node")
    yield module.SaveImageWithMetaData
    for name in [key for key in sys.modules if key.startswith(package.__name__)]:
        sys.modules.pop(name, None)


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


def snapshot():
    return {"id": "graph", "version": 0.4, "last_node_id": 1, "last_link_id": 0,
            "nodes": [{"id": 1, "type": "SaveImageWithMetaData",
                       "widgets_values": ["name", "", "jpg_with_json"]}], "links": []}


@pytest.mark.parametrize("fmt", ["png", "png_with_json", "jpg_with_json", "webp_with_json"])
@pytest.mark.parametrize("scope", ["full", "workflow_only"])
@pytest.mark.parametrize("omit", [False, True])
def test_output_policy(node_class, tmp_path, fmt, scope, omit):
    from PIL import Image

    root = snapshot()
    root["extensions"] = {"other": {"workflow": snapshot()}, "workflow": snapshot()}
    root["extra"] = {"workflow": snapshot()}
    info = {"workflow": root, "other": 1}
    before = json.dumps(info)
    expected = json.loads(before)["workflow"]
    if omit:
        del expected["extensions"]["workflow"]
    node_class().save_images(
        np.zeros((1, 8, 8, 3), dtype=np.float32), filename_prefix="image",
        extra_pnginfo=info, output_format=fmt, metadata_scope=scope, pnginfo_dict={},
        prompt={"1": {}}, omit_sidecar_history=omit,
    )
    assert json.dumps(info) == before
    if fmt.startswith("png"):
        with Image.open(next(tmp_path.glob("*.png"))) as image:
            assert json.loads(image.info["workflow"]) == expected
            assert ("other" in image.info) == (scope == "full")
    if fmt.endswith("_with_json"):
        assert json.loads(next(tmp_path.glob("*.json")).read_text()) == expected


@pytest.mark.parametrize("nested", [
    None, [], {}, "text", {**snapshot(), "nodes": []}, {**snapshot(), "version": 1},
    {**snapshot(), "last_node_id": True}, {**snapshot(), "links": {}},
    {**snapshot(), "nodes": [{"type": "Other"}]},
    {**snapshot(), "nodes": [{**snapshot()["nodes"][0], "widgets_values_named": {"output_format": "png"}}]},
])
def test_non_candidates_preserved(node_class, nested):
    info = {"workflow": {**snapshot(), "extensions": {"workflow": nested}}}
    assert node_class._without_sidecar_history(info) is info


def test_wrapper_collision_and_path_copy(node_class):
    root = snapshot()
    info = {"workflow": {**root, "workflow": snapshot(), "extensions": {"workflow": snapshot()}}}
    clean = node_class._without_sidecar_history
    assert clean(info) is info
    del info["workflow"]["extensions"]
    result = clean(info)
    assert result["workflow"] == root
    assert result["workflow"]["nodes"] is root["nodes"]
    assert clean(result) is result
    assert "workflow" in info["workflow"]
