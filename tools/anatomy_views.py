import math
import sys
from pathlib import Path

import bpy

out = Path(sys.argv[-1])
s = bpy.context.scene
for obj in list(s.objects):
    if obj.name not in ["Geometry", "Globe 0", "Globe 1"]:
        obj.hide_render = True
bpy.ops.object.camera_add()
cam = bpy.context.object
s.camera = cam
cam.data.type = "ORTHO"
s.render.engine = "BLENDER_WORKBENCH"
s.display.shading.color_type = "VERTEX"
s.render.resolution_percentage = 100
s.render.resolution_x = 480
s.render.resolution_y = 540
s.display.render_aa = "8"
for angle in [0, -45, 45, -90, 90, 180, 1]:
    a = math.radians(angle)
    cam.location = (8 * math.sin(a), -8 * math.cos(a), 0.04 if angle == 1 else 0)
    cam.rotation_euler = (math.pi / 2, 0, a)
    cam.data.ortho_scale = 1.15 if angle == 1 else 2.85
    s.render.filepath = str(out / f"view{angle}.png")
    bpy.ops.render.render(write_still=True)
