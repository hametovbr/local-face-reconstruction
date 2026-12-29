"""Blender eye clearance and non-destructive regional review."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

out = Path(sys.argv[-1])
data = np.load(out / "candidate.npz")


def coords(v):
    return (v[:, [0, 2, 1]] * [1, -1, 1]).astype("f")


for name in ["Geometry", "Segmented color"]:
    obj = bpy.data.objects[name]
    for label, k in [
        ("Broad proportions", "coarse"),
        ("Lids and nose", "local"),
        ("Lip trial", "lips"),
    ]:
        key = obj.shape_key_add(name=label, from_mix=False)
        base = np.array([p.co[:] for p in obj.data.shape_keys.key_blocks[0].data])
        key.data.foreach_set("co", (base + coords(data[k])).astype("f").ravel())
        key.value = float(k != "lips")
bpy.context.view_layer.update()
head = bpy.data.objects["Geometry"]
tree = BVHTree.FromObject(head, bpy.context.evaluated_depsgraph_get())
eyes = []
for i, row in enumerate(data["eyes"]):
    center = coords(row[None, :3])[0]
    near = tree.find_nearest(center)[3]
    radius = min(row[3], near - 0.0008)
    if not 0.10 < radius < 0.17:
        raise ValueError("Check eye socket")
    eyes.append([radius, near - radius])
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=128, ring_count=128, radius=radius, location=center
    )
    eye = bpy.context.object
    eye.name = "Globe " + str(i)
    mesh = eye.data
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    rgb = mesh.color_attributes.new(name="Iris", type="FLOAT_COLOR", domain="POINT")
    for vertex, item in zip(mesh.vertices, rgb.data, strict=True):
        x, z, back = vertex.co
        y = -back
        vertex.co = (x, y, z)
        r = np.hypot(x, z) / radius
        col = (0.72, 0.68, 0.62)
        if y < 0 and r < 0.49:
            col = (0.035, 0.023, 0.015) if r > 0.43 else (0.115, 0.065, 0.035)
        if y < 0 and r < 0.2:
            col = (0.004, 0.003, 0.003)
        item.color = (*col, 1)
    mat = bpy.data.materials.new("Placeholder iris")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeVertexColor")
    node.layer_name = "Iris"
    mat.node_tree.links.new(
        node.outputs[0], mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
    )
    mesh.materials.append(mat)
    twin = eye.copy()
    twin.location.x += 2
    bpy.context.collection.objects.link(twin)
(out / "eyes.json").write_text(json.dumps(eyes))
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = head
head.select_set(True)
bpy.ops.wm.save_as_mainfile(filepath=str(out / "anatomy.blend"))
