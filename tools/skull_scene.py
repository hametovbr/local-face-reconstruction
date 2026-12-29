"""Attach a reversible cranial adjustment to a finished Blender portrait."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contour_scene import audit, coords, positions
from portrait_material import verify

KEY = "Cranial proportions"
HAIR = "Short hair • illustrative"


def hair_layer(hair, head, s):
    # The companion hairstyle stores eight vertices per strand followed
    # by its fitted scalp. Move each strand rigidly from its root. Transfer
    # each scalp point separately to keep the fine undercoat attached.
    mesh = hair.data
    uv = np.empty((len(mesh.loops), 2), "f")
    mesh.uv_layers["Strands"].data.foreach_get("uv", uv.ravel())
    cap = np.flatnonzero(uv[:, 1] > 0.5)
    if not len(cap) or cap[0] % 12 or np.any(uv[cap[0] :, 1] <= 0.5):
        raise ValueError("Unexpected hairstyle topology")
    split = int(cap[0] // 12) * 8
    flat = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", flat.ravel())
    roots = flat[:split].reshape(-1, 8, 3)[:, :2].mean(1)
    pts = np.vstack([roots, flat[split:]])
    ref = coords(s["pre_skull"])
    tri = s["q"][:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    delta = coords(s["v"]) - ref
    tree = BVHTree.FromPolygons(ref.tolist(), tri.tolist(), all_triangles=True)
    offsets = np.empty_like(pts)
    worst = 0.0
    for j, p in enumerate(pts):
        point, _, face, dist = tree.find_nearest(Vector(p))
        worst = max(worst, dist)
        ids = tri[face]
        offsets[j] = barycentric_transform(point, *map(Vector, ref[ids]), *map(Vector, delta[ids]))
    if worst > 0.004:
        raise ValueError("The hairstyle was not fitted to this input head")
    full = np.vstack([np.repeat(offsets[: len(roots)], 8, axis=0), offsets[len(roots) :]])
    hair.shape_key_add(name="Rest", from_mix=False)
    layer = hair.shape_key_add(name=KEY, from_mix=False)
    layer.data.foreach_set("co", (flat + full).ravel())
    driver = layer.driver_add("value").driver
    driver.type = "AVERAGE"
    var = driver.variables.new()
    var.type = "SINGLE_PROP"
    target = var.targets[0]
    target.id_type = "KEY"
    target.id = head.data.shape_keys
    target.data_path = target.id.key_blocks[KEY].path_from_id("value")
    print("Hair roots", len(roots), "max distance", worst, flush=True)
    return split


def attach(s):
    head = bpy.data.objects["Head"]
    if (
        KEY in head.data.shape_keys.key_blocks
        or np.max(abs(positions(head) - coords(s["pre_skull"]))) > 1e-5
    ):
        raise ValueError("Load the unmodified contour portrait with all fitted layers active")
    prev = head.data.shape_keys.key_blocks["Eyelid contours"]
    layer = head.shape_key_add(name=KEY, from_mix=False)
    layer.relative_key = prev
    layer.data.foreach_set("co", coords(s["v"]).ravel())
    layer.value = 1
    head.active_shape_key_index = len(head.data.shape_keys.key_blocks) - 1
    hair = bpy.data.objects.get(HAIR)
    split = hair_layer(hair, head, s) if hair else None
    bpy.context.view_layer.update()
    return split


def validate(s, split):
    head = bpy.data.objects["Head"]
    hair = bpy.data.objects.get(HAIR)
    layer = head.data.shape_keys.key_blocks[KEY]
    checks = []
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        layer.value = value
        bpy.context.view_layer.update()
        expected = s["pre_skull"] * (1 - value) + s["v"] * value
        err = float(abs(positions(head) - coords(expected)).max())
        tree, hits = audit(head)
        clearance = []
        for i, eye in enumerate(s["eyes"]):
            center = coords(eye[None, :3])[0]
            radii = np.linalg.norm(positions(bpy.data.objects[f"Globe {i}"]) - center, axis=1)
            if np.max(abs(radii - eye[3])) > 1.0e-5:
                raise ValueError("Globe moved")
            clearance.append(float(tree.find_nearest(center)[3] - radii.max()))
        if err > 1e-5 or hits or min(clearance) < 0.00015:
            raise ValueError("Invalid intermediate head surface")
        row = {"value": value, "max_error": err, "overlaps": len(hits), "clearance": clearance}
        if split is not None:
            if abs(hair.data.shape_keys.key_blocks[KEY].value - value) > 1.0e-6:
                raise ValueError("Broken scalp driver")
            v = positions(hair)
            roots = v[:split].reshape(-1, 8, 3)[:, :2].mean(1)
            limit = max(
                tree.find_nearest(Vector(p))[3] for p in np.vstack([roots[::19], v[split:]])
            )
            if limit > 0.004:
                raise ValueError("Detached undercoat")
            row["max_sampled_distance"] = limit
        checks.append(row)
    return checks


def build(folder):
    hair = bpy.data.objects.get(HAIR)
    textured = bpy.data.objects["Head"].data.uv_layers.get("Portrait") is not None
    name = "hair" if hair else "color" if textured else "clay"
    file = {
        "hair": "portrait-short-hair.blend",
        "color": "portrait-textured.blend",
        "clay": "portrait.blend",
    }[name]
    target = folder / file
    if target.exists():
        raise FileExistsError(target)
    with np.load(folder / "shape.npz") as data:
        s = dict(data)
    split = attach(s)
    logs = folder / name
    logs.mkdir(parents=True, exist_ok=True)
    if not np.allclose(positions(bpy.data.objects["Head"]), coords(s["v"]), atol=1.0e-6):
        raise ValueError("Unexpected head coordinates")
    bpy.ops.wm.save_as_mainfile(filepath=str(target), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(target), use_scripts=False)
    checks = validate(s, split)
    if textured:
        verify(folder, logs)
    if split is not None and not bpy.data.images["Short hair palette"].packed_file:
        raise ValueError("Missing hair texture")
    (logs / "skull-check.json").write_text(json.dumps(checks, indent=2))
    print("Verified", file, checks[-1], flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[-1]).resolve())
