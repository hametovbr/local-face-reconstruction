"""Open detail.blend in Blender and supply the fusion directory after --."""

import sys
from pathlib import Path

import bpy
import numpy as np

out = Path(sys.argv[sys.argv.index("--") + 1])
data = np.load(out / "layers.npz")


def coords(v):
    return (v[:, [0, 2, 1]] * [1, -1, 1]).astype("f")


for name in ["Geometry", "Segmented color"]:
    obj = bpy.data.objects[name]
    base = obj.data.shape_keys.key_blocks["Depth consensus"]
    assert np.allclose([p.co[:] for p in base.data], coords(data["prior"]))
    for label, field in [("Relative depths", "depth"), ("Normal integration", "normal")]:
        key = obj.shape_key_add(name=label, from_mix=False)
        key.relative_key = base
        key.data.foreach_set("co", coords(data["prior"] + data[field]).ravel())
        key.value = 1
    if name == "Geometry":
        before = obj.copy()
        before.data = obj.data.copy()
        before.name = "Prior"
        for key in list(before.data.shape_keys.key_blocks)[-2:]:
            key.value = 0
        bpy.context.collection.objects.link(before)
        before.location.x = -2
        obj.location.x = 0
    else:
        obj.location.x = 2
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_distance = 6.5
bpy.ops.wm.save_as_mainfile(filepath=str(out / "fusion.blend"))
