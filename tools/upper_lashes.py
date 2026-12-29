"""Attach removable tapered lashes to the upper eyelids in a review scene."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portrait_material import verify


def roots(tree, eye, side, rng):
    # Query the actual orthographic opening so the roots follow small
    # asymmetric details of the lids. Coordinates here use Y up.
    c, r = eye[:3], eye[3]
    for k in range(107):
        u = (k + rng.uniform(0.06, 0.94)) / 107
        x = (u * 1.52 - 0.677) * side
        last = None
        for y in np.linspace(0.59, -0.14, 89):
            p = c + [r * x, r * y, 0.65]
            hit = tree.ray_cast(p, (0, 0, -1))
            sphere = r * np.sqrt(max(1 - x * x - y * y, 0))
            if hit[0] is None or hit[0].z < c[2] + sphere:
                if last is None:
                    break
                p[1] = last + r * rng.uniform(0.021, 0.048)
                anchor, _, face, _ = tree.ray_cast(p, (0, 0, -1))
                if anchor is not None and anchor.z > c[2] + sphere:
                    yield u, anchor, face
                break
            last = p[1]


def geometry(data):
    q, v = data["q"], data["v"]
    prior = data["ear_layer"]
    tris = q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    tree = BVHTree.FromPolygons(v.tolist(), tris.tolist(), all_triangles=True)
    rng = np.random.default_rng(907)
    current, rest = [], []
    for side, eye in zip((-1, 1), data["eyes"], strict=True):
        for u, root, idx in roots(tree, eye, side, rng):
            ids = tris[idx]
            basis = barycentric_transform(root, *map(Vector, v[ids]), *map(Vector, prior[ids]))
            # Short fine strands fan outward, tapering towards both ends
            # of the lash line. Use the same strand shape at both key values.
            arc = np.sin(np.pi * u) ** 0.65
            length = eye[3] * (0.135 + 0.177 * arc) * rng.uniform(0.72, 1.19)
            width = eye[3] * rng.uniform(0.0019, 0.0039)
            curl = rng.normal(0.25, 0.073)
            sweep = side * (0.98 * u - 0.195) + rng.normal(0, 0.082)
            slope = rng.normal(-0.19, 0.084)
            t = np.array([0, 0.27, 0.54, 0.79, 1.0])
            path = length * np.column_stack(
                [sweep * t, (slope * t + curl * t * t), t - 0.14 * t * t]
            )
            path[:, 2] -= 0.00055
            delta = np.array([1.0, -0.28 * sweep, -0.34 * sweep]) * width
            off = np.array([0.88, 1.0, 0.79, 0.45, 0.055])[:, None] * delta
            strips = np.stack([path + off, path - off], 1).reshape(-1, 3)
            current.append(strips + np.array(root))
            rest.append(strips + np.array(basis))
    if len(current) < 100:
        raise ValueError("Too few reliable upper lid anchors")

    def xyz(rows):
        return (np.vstack(rows)[:, [0, 2, 1]] * [1, -1, 1]).astype("f")

    quads = (
        np.arange(len(current))[:, None, None] * 10
        + np.arange(4)[None, :, None] * 2
        + np.array([0, 2, 3, 1])
    ).reshape(-1, 4)
    return xyz(rest), xyz(current), quads


def attach(folder):
    with np.load(folder / "shape.npz") as data:
        prior, current, q = geometry(data)
    mesh = bpy.data.meshes.new("Upper lash strands")
    mesh.from_pydata(prior.tolist(), [], q.tolist())
    mesh.update()
    obj = bpy.data.objects.new("Upper lashes", mesh)
    bpy.context.collection.objects.link(obj)
    obj.shape_key_add(name="Rest", from_mix=False)
    layer = obj.shape_key_add(name="Follow lids", from_mix=False)
    layer.data.foreach_set("co", current.ravel())
    source = bpy.data.objects["Head"].data.shape_keys
    driver = layer.driver_add("value").driver
    driver.type = "AVERAGE"
    var = driver.variables.new()
    var.type = "SINGLE_PROP"
    target = var.targets[0]
    target.id_type = "KEY"
    target.id = source
    target.data_path = source.key_blocks["Eyelid contours"].path_from_id("value")
    mat = bpy.data.materials.new("Lashes")
    col = (0.038, 0.017, 0.011, 1)
    mat.diffuse_color = col
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = col
    shader.inputs["Roughness"].default_value = 0.70
    mesh.materials.append(mat)
    bpy.context.view_layer.update()
    print("Attached", len(q) // 4, "upper lashes", flush=True)


if __name__ == "__main__":
    folder, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    out.mkdir(parents=True)
    verify(folder, out)
    attach(folder)
    path = out / "portrait-textured.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    verify(folder, out)
