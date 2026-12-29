"""Blender background export of neutral and segmented versions."""

import sys
from pathlib import Path

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
d = np.load(out / "detail.npz")


def coords(v):
    return v[:, [0, 2, 1]] * [1, -1, 1]


mesh = bpy.data.meshes.new("Dense head")
mesh.from_pydata(coords(d["v"]).tolist(), [], d["q"].tolist())
mesh.update()
if mesh.validate():
    raise ValueError("Mesh failed validation")
mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
mesh.uv_layers.new(name="Template").data.foreach_set("uv", d["uv"].astype("f").ravel())
head = bpy.data.objects.new("Geometry", mesh)
bpy.context.collection.objects.link(head)
head.shape_key_add(name="Shared fit")
key = head.shape_key_add(name="Depth consensus")
key.data.foreach_set("co", coords(d["moved"]).astype("f").ravel())
key.value = 1
head.location.x = -1
head.vertex_groups.new(name="Supported").add(
    np.flatnonzero(d["confidence"] > 0).tolist(), 1, "REPLACE"
)
smooth = head.modifiers.new("Preview smoothing", "SMOOTH")
smooth.factor = 0.75
smooth.iterations = 12
paint = head.copy()
paint.data = mesh.copy()
paint.name = "Segmented color"
paint.location.x = 1
bpy.context.collection.objects.link(paint)
a = paint.data.color_attributes.new(name="Projection", type="FLOAT_COLOR", domain="POINT")
colors = np.column_stack([d["color"] ** 2.2, np.ones(len(d["v"]))])
a.data.foreach_set("color", colors.astype("f").ravel())
mat = bpy.data.materials.new("Projection")
mat.use_nodes = True
c = mat.node_tree.nodes.new("ShaderNodeVertexColor")
c.layer_name = "Projection"
mat.node_tree.links.new(
    c.outputs[0], mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
)
paint.data.materials.append(mat)
bpy.context.view_layer.objects.active = head
head.select_set(True)
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        s = area.spaces.active
        s.region_3d.view_distance = 4.5
        s.region_3d.view_rotation = (0.70710678, 0.70710678, 0, 0)
        s.region_3d.view_perspective = "ORTHO"
        s.shading.type = "SOLID"
        s.shading.color_type = "VERTEX"
        s.overlay.show_overlays = False
bpy.ops.wm.save_as_mainfile(filepath=str(out / "detail.blend"))
