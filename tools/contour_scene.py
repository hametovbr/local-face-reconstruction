"""Blender background step for a contour candidate, with reversible eye movement."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/local_face_reconstruction/geometry")
)
from portrait_scene import audit, coords


def positions(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    obj = obj.evaluated_get(dg)
    v = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", v.ravel())
    matrix = np.array(obj.matrix_world)
    return v @ matrix[:3, :3].T + matrix[:3, 3]


def layers(head, s):
    if not np.allclose(positions(head), coords(s["initial"]), atol=1.0e-6):
        raise ValueError("Load the original neutral portrait with every shape layer active")
    prev = head.data.shape_keys.key_blocks["Eye sockets"]
    for label, field in [
        ("Lower face", "lower"),
        ("Ear contours", "ear_layer"),
        ("Eyelid contours", "v"),
    ]:
        key = head.shape_key_add(name=label, from_mix=False)
        key.relative_key = prev
        key.data.foreach_set("co", coords(s[field]).ravel())
        key.value = 1
        prev = key
    for i, shift in enumerate(coords(s["eyes"][:, :3] - s["initial_eyes"][:, :3])):
        eye = bpy.data.objects[f"Globe {i}"]
        eye.shape_key_add(name="Rest", from_mix=False)
        move = eye.shape_key_add(name="Follow lids", from_mix=False)
        arr = np.empty((len(eye.data.vertices), 3), "f")
        eye.data.vertices.foreach_get("co", arr.ravel())
        # A refined opening may change the fitted globe radius. Scale in
        # globe-local space before translating, using the same lid driver.
        scale = float(s["eyes"][i, 3] / s["initial_eyes"][i, 3])
        move.data.foreach_set("co", (arr * scale + shift).ravel())
        driver = move.driver_add("value").driver
        driver.type = "AVERAGE"
        channel = driver.variables.new()
        channel.type = "SINGLE_PROP"
        source = channel.targets[0]
        source.id_type = "KEY"
        source.id = head.data.shape_keys
        source.data_path = prev.path_from_id("value")
    bpy.context.view_layer.update()


def validate(head, s):
    keys = head.data.shape_keys.key_blocks
    checks = []
    for a, b, c in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.5), (1, 1, 1)]:
        keys["Lower face"].value = a
        keys["Eyelid contours"].value = b
        keys["Ear contours"].value = c
        bpy.context.view_layer.update()
        expected = (
            s["initial"]
            + a * (s["lower"] - s["initial"])
            + c * (s["ear_layer"] - s["lower"])
            + b * (s["v"] - s["ear_layer"])
        )
        error = float(abs(positions(head) - coords(expected)).max())
        if error > 1e-5:
            raise ValueError("Unexpected key deformation")
        tree, hits = audit(head)
        clearance = []
        for i, eye in enumerate(s["initial_eyes"] + b * (s["eyes"] - s["initial_eyes"])):
            center = coords(eye[None, :3])[0]
            radii = np.linalg.norm(positions(bpy.data.objects[f"Globe {i}"]) - center, axis=1)
            if np.ptp(radii) > 1.0e-5 or abs(radii.max() - eye[3]) > 1.0e-5:
                raise ValueError("Eye center or radius mismatch")
            clearance.append(float(tree.find_nearest(center)[3] - radii.max()))
        row = {
            "lower": a,
            "lids": b,
            "ears": c,
            "overlaps": len(hits),
            "clearance": clearance,
            "error": error,
        }
        checks.append(row)
        print(row, flush=True)
        if hits or min(clearance) < 0.00015:
            raise ValueError("Unsafe contour candidate")
    return checks


if __name__ == "__main__":
    out = Path(sys.argv[-1]).resolve()
    target = out / "portrait.blend"
    s = dict(np.load(out / "shape.npz"))
    if target.exists():
        raise FileExistsError(target)
    head = bpy.data.objects["Head"]
    layers(head, s)
    checks = validate(head, s)
    (out / "audit.json").write_text(json.dumps(checks, indent=2))
    bpy.ops.wm.save_as_mainfile(filepath=str(target))
