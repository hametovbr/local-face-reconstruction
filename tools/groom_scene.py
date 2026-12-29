"""Build the swept haircut and independent eyebrow strands on the skin portrait."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json

from portrait_material import verify
from short_hair import gate, groom, unit
from skin_scene import camera, gpu, lights, render
from skull_scene import HAIR, KEY, hair_layer, validate


def brows(roots, head):
    data = np.load(roots / "brows.npy")
    rng = np.random.default_rng(814)
    count = len(data)
    p, n = data[:, :3], data[:, 3:6]
    u, d, arch = data[:, 6:9].T
    sign = np.sign(p[:, 0])
    direction = arch + 0.67 * (1 - gate(u, 0.06, 0.33)) - 0.19 * d - 0.32 * gate(u, 0.51, 0.91)
    direction += rng.normal(0, 0.162, count)
    vec = np.column_stack([sign, direction, np.zeros(count)])
    t = unit(vec - n * (vec * n).sum(1, keepdims=True))
    b = unit(np.cross(n, t))
    length = rng.uniform(0.024, 0.056, count) * (0.75 + 0.25 * gate(u, 0, 0.24))
    width = rng.uniform(0.00045, 0.00092, count)
    time = np.linspace(0, 1, 6)[None, :, None]
    offset = length[:, None, None] * time
    lift = 0.00016 + 0.0055 * np.sin(time * 2.35) - 0.43 * offset**2
    curve = (-sign * (0.0035 + 0.003 * d) + rng.normal(0, 0.002, count))[:, None, None]
    center = p[:, None] + t[:, None] * offset + n[:, None] * lift + b[:, None] * curve * time**2
    side = b[:, None] * width[:, None, None] * (1 - time**2 * 0.96) * 0.5
    xyz = np.stack([center - side, center + side], 2).reshape(-1, 3)

    def coords(x):
        return (x[:, [0, 2, 1]] * [1, -1, 1]).astype("f")

    first = np.arange(count)[:, None] * 12 + np.arange(5) * 2
    quads = first.reshape(-1, 1) + [0, 2, 3, 1]
    mesh = bpy.data.meshes.new("Brow fibers")
    mesh.from_pydata(coords(xyz).tolist(), [], quads.tolist())
    ob = bpy.data.objects.new("Eyebrows", mesh)
    bpy.context.collection.objects.link(ob)
    for j, tone in enumerate([(0.028, 0.014, 0.009), (0.053, 0.027, 0.016), (0.088, 0.045, 0.024)]):
        mat = bpy.data.materials.new("Brow " + str(j))
        mat.diffuse_color = (*tone, 1.0)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = mat.diffuse_color
        shader.inputs["Roughness"].default_value = 0.59
        shader.inputs["Specular IOR Level"].default_value = 0.2
        mesh.materials.append(mat)
    mesh.polygons.foreach_set(
        "material_index", np.repeat(rng.choice(3, count, p=[0.42, 0.4, 0.18]), 5).astype("i")
    )
    ob.shape_key_add(name="Rest", from_mix=False)
    layer = ob.shape_key_add(name="Return to original skull", from_mix=False)
    layer.data.foreach_set("co", coords(xyz + np.repeat(data[:, 9:], 12, axis=0)).ravel())
    driver = layer.driver_add("value").driver
    var = driver.variables.new()
    var.type = "SINGLE_PROP"
    var.name = "amount"
    target = var.targets[0]
    target.id_type = "KEY"
    target.id = head.data.shape_keys
    target.data_path = target.id.key_blocks[KEY].path_from_id("value")
    driver.expression = "1-amount"
    return ob


def shoot(out):
    s = bpy.context.scene
    gpu(s)
    lights(s)
    s.cycles.samples = 24
    for name, yaw in [("front", 0), ("quarter", 38), ("reverse", -38), ("side", 90), ("back", 180)]:
        camera(s.camera, yaw)
        render(s, out / (name + ".png"))
    for mode in ["left", "right"]:
        lights(s, mode)
        camera(s.camera)
        render(s, out / (mode + ".png"))
    lights(s)
    camera(s.camera, 0, 0, 1.31, (0, -0.8, 0.26))
    s.cycles.samples = 48
    render(s, out / "brows.png")
    camera(s.camera, 25, 0, 1.48, (0, -0.5, 0.57))
    render(s, out / "edge.png")


def build(portrait, roots, out):
    out.mkdir(parents=True)
    with np.load(portrait / "shape.npz") as data:
        s = dict(data)
    head = bpy.data.objects["Head"]
    brows(roots, head)
    groom(portrait, roots, 135000, swept=True)
    hair = bpy.data.objects[HAIR]
    split = hair_layer(hair, head, s)
    bpy.context.view_layer.update()
    target = out / "portrait.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(target), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(target), use_scripts=False)
    verify(portrait, out)
    checks = validate(s, split)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    from contour_scene import positions
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    head = bpy.data.objects["Head"]
    brows_obj = bpy.data.objects["Eyebrows"]
    report = []
    for f in [0.0, 0.5, 1.0]:
        head.data.shape_keys.key_blocks[KEY].value = f
        bpy.context.view_layer.update()
        tree = BVHTree.FromPolygons(positions(head).tolist(), s["q"].tolist())
        root = positions(brows_obj).reshape(-1, 12, 3)[:, :2].mean(1)
        errors = [tree.find_nearest(Vector(p))[3] for p in root]
        report.append([f, len(root), max(errors)])
        if max(errors) > 0.001:
            raise ValueError("Detached brow roots")
    (out / "brows.json").write_text(json.dumps(report))
    shoot(out / "after")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    if len(args) == 1:
        shoot(Path(args[0]))
    else:
        build(*map(Path, args))
