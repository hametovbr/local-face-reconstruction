"""Run in Blender with the generated head open and -- <fit-directory>."""

import sys
from pathlib import Path

import bpy
import numpy as np

folder = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
head = bpy.data.objects["Head"]
with np.load(folder / "fit.npz") as fit:
    v = fit["vertices"]
    assert np.array_equal(fit["faces"], [p.vertices[:] for p in head.data.polygons])
head.shape_key_add(name="Template")
key = head.shape_key_add(name="Shared identity")
key.data.foreach_set(
    "co", np.ascontiguousarray(v[:, [0, 2, 1]] * [1, -1, 1], dtype=np.float32).ravel()
)
key.value = 1
head.data.materials.clear()
for shift, name in [(-2.1, "direct"), (2.1, "diffuse")]:
    obj = head.copy()
    obj.data = head.data.copy()
    bpy.context.collection.objects.link(obj)
    obj.location.x += shift
    obj.name = name
    uv = obj.data.uv_layers.new(name="Review")
    for poly in obj.data.polygons:
        front = min(v[j, 2] for j in poly.vertices) > 0.25
        for i in poly.loop_indices:
            j = obj.data.loops[i].vertex_index
            uv.data[i].uv = v[j, :2] / 2.6 + 0.5 if front else (0, 0)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    coords = nodes.new("ShaderNodeUVMap")
    coords.uv_map = uv.name
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(folder / (name + ".png")))
    tex.image.pack()
    link(coords.outputs[0], tex.inputs[0])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.35, 0.35, 0.35, 1)
    link(tex.outputs["Alpha"], mix.inputs[0])
    link(tex.outputs["Color"], mix.inputs[2])
    link(mix.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])
    obj.data.materials.append(mat)
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        space = area.spaces.active
        space.region_3d.view_distance = 6
        space.region_3d.view_location = (0, 0, 0)
        space.region_3d.view_rotation = (0.70710678, 0.70710678, 0, 0)
        space.region_3d.view_perspective = "ORTHO"
        space.shading.type = "MATERIAL"
        space.overlay.show_overlays = False
bpy.ops.wm.save_as_mainfile(filepath=str(folder / "review.blend"))
