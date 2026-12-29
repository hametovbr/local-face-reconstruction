"""Blender background preview for an exported portrait. Never resaves the input scene."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def preview(folder):
    folder.mkdir(parents=True)
    s = bpy.context.scene
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    s.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.84
    s.render.engine = "BLENDER_WORKBENCH"
    s.display.shading.color_type = "VERTEX"
    s.display.shading.background_type = "WORLD"
    s.world = bpy.data.worlds.new("Review")
    s.world.color = (0.055, 0.061, 0.071)
    s.render.resolution_percentage = 100
    s.render.resolution_x = 768
    s.render.resolution_y = 832
    s.render.image_settings.file_format = "PNG"
    s.display.render_aa = "8"

    def shot(angle, filename, z=-0.025):
        a = math.radians(angle)
        cam.location = (8 * math.sin(a), -8 * math.cos(a), z)
        cam.rotation_euler = (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        s.render.filepath = str(folder / filename)
        bpy.ops.render.render(write_still=True)

    shot(0, "front.png")
    shot(35, "three-quarter.png")
    cam.data.ortho_scale = 1.19
    shot(0, "eyes.png", 0.025)
    shot(-20, "lips.png", -0.54)
    cam.data.ortho_scale = 2.84
    for i in range(144):
        shot(i * 360 / 144, f"frame{i:03d}.png")


if __name__ == "__main__":
    preview(Path(sys.argv[-1]))
