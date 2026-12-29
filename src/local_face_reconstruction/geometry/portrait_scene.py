"""Assemble the neutral portrait, test the eye sockets, and keep shape layers editable."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def coords(v):
    return (v[:, [0, 2, 1]] * [1, -1, 1]).astype("f")


def surface(name, v, q, uv):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords(v).tolist(), [], q.tolist())
    mesh.update()
    if mesh.validate():
        raise ValueError("Invalid head mesh")
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.uv_layers.new(name="Template").data.foreach_set("uv", uv.astype("f").ravel())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def audit(obj):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(obj, dg)
    faces = obj.evaluated_get(dg).data.polygons
    collisions = [
        (i, j)
        for i, j in tree.overlap(tree)
        if i < j and set(faces[i].vertices).isdisjoint(faces[j].vertices)
    ]
    return tree, collisions


def globe(center, radius, i):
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
        vertex.co = (x, -back, z)
        r = np.hypot(x, z) / radius
        col = (0.72, 0.68, 0.62)
        if back > 0 and r < 0.49:
            col = (0.035, 0.023, 0.015) if r > 0.43 else (0.115, 0.065, 0.035)
        if back > 0 and r < 0.20:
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
    return eye


def assemble(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with np.load(folder / "shape.npz") as data:
        v, q, uv = data["v"], data["q"], data["uv"]
        head = surface("Head", data["basis"], q, uv)
        base = head.shape_key_add(name="Template")
        for field, label in [
            ("proportions", "Neutral proportions"),
            ("neutral", "Lip volume"),
            ("detail", "Measured relief"),
            ("v", "Eye sockets"),
        ]:
            key = head.shape_key_add(name=label, from_mix=False)
            key.relative_key = base
            key.data.foreach_set("co", coords(data[field]).ravel())
            key.value = 1
            base = key
        projection = head.data.color_attributes.new(
            name="Projected color", type="FLOAT_COLOR", domain="POINT"
        )
        projection.data.foreach_set(
            "color", np.column_stack([data["color"] ** 2.2, np.ones(len(v))]).astype("f").ravel()
        )
        clay = head.data.color_attributes.new(name="Clay", type="FLOAT_COLOR", domain="POINT")
        clay.data.foreach_set("color", np.tile([0.55, 0.55, 0.55, 1], len(v)).astype("f"))
        head.data.color_attributes.active_color = clay
        tree, hits = audit(head)
        print(
            "nonadjacent face overlaps",
            len(hits),
            [v[q[i]].mean(0).round(3).tolist() for i, j in hits[:6]],
            flush=True,
        )
        clearance = []
        for i, row in enumerate(data["eyes"]):
            center = coords(row[None, :3])[0]
            near = tree.find_nearest(center)[3]
            radius = min(row[3], near - 0.0008)
            if not 0.09 < radius < 0.18:
                raise ValueError("Check eye socket")
            clearance.append([radius, near - radius])
            globe(center, radius, i)
        report = {
            "vertices": len(v),
            "faces": len(q),
            "nonadjacent_intersections": len(hits),
            "eye_clearance": clearance,
        }
        print(report, flush=True)
        (folder / "audit.json").write_text(json.dumps(report, indent=2))
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = head
    head.select_set(True)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            s = area.spaces.active
            s.region_3d.view_distance = 3.1
            s.region_3d.view_rotation = (0.70710678, 0.70710678, 0, 0)
            s.region_3d.view_perspective = "ORTHO"
            s.shading.type = "SOLID"
            s.shading.color_type = "VERTEX"
            s.overlay.show_overlays = False
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "portrait.blend"))


if __name__ == "__main__":
    assemble(Path(sys.argv[-1]))
