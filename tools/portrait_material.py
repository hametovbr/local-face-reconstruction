"""Blender background utility. Add packed texture layers to a copy of a portrait."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def apply_image(obj, path, uv, label):
    mesh = obj.data
    layer = mesh.uv_layers.new(name="Portrait")
    layer.data.foreach_set("uv", uv.astype("f").ravel())
    mesh.uv_layers.active = layer
    layer.active_render = True
    mat = bpy.data.materials.new(name=label)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    shader = nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = 0.58 if obj.name == "Head" else 0.28
    shader.inputs["Specular IOR Level"].default_value = 0.2 if obj.name == "Head" else 0.38
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-420, 320)
    tex.image = bpy.data.images.load(str(path))
    tex.image.pack()
    tex.image.filepath = "//" + path.name
    coords = nodes.new("ShaderNodeUVMap")
    coords.uv_map = layer.name
    coords.location = (-650, 320)
    mat.node_tree.links.new(coords.outputs[0], tex.inputs["Vector"])
    mat.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    nodes.active = tex
    mesh.materials.clear()
    mesh.materials.append(mat)
    mesh.update()


def review_lighting(shading):
    shading.light = "STUDIO"
    shading.studio_light = "paint.sl"
    shading.color_type = "TEXTURE"
    shading.show_specular_highlight = False
    shading.show_object_outline = False
    shading.show_cavity = False
    shading.show_shadows = False


def verify(portrait, out):
    head = bpy.data.objects["Head"]
    dg = bpy.context.evaluated_depsgraph_get()
    mesh = head.evaluated_get(dg).data
    v = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", v.ravel())
    q = np.empty((len(mesh.polygons), 4), "i")
    mesh.loops.foreach_get("vertex_index", q.ravel())
    with np.load(portrait / "shape.npz") as data:
        error = float(abs(data["v"] - v[:, [0, 2, 1]] * [1, 1, -1]).max())
        if error > 1e-5 or not np.array_equal(q, data["q"]):
            raise ValueError("Geometry changed")
        original = np.empty(data["uv"].shape, "f")
        mesh.uv_layers["Template"].data.foreach_get("uv", original.ravel())
        if not np.allclose(data["uv"], original):
            raise ValueError("Original UV layer changed")
    images = {}
    for name in ["Head", "Globe 0", "Globe 1"]:
        obj = bpy.data.objects[name]
        img = obj.active_material.node_tree.nodes.active.image
        if (
            not img.packed_file
            or obj.data.uv_layers.active.name != "Portrait"
            or len(img.packed_file.data) == 0
        ):
            raise ValueError("Texture is missing")
        images[name] = list(img.size)
    audit = {
        "packed_textures": images,
        "evaluated_vertex_max_error": error,
        "quad_count": len(q),
        "vertex_count": len(v),
        "shape_keys": {key.name: key.value for key in head.data.shape_keys.key_blocks},
    }
    (out / "material-check.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)


def apply(out):
    head = bpy.data.objects["Head"]
    apply_image(
        head,
        out / "portrait-color.png",
        np.load(out / "portrait-uv.npy"),
        "Portrait • photographic color",
    )
    for i in [0, 1]:
        eye = bpy.data.objects[f"Globe {i}"]
        v = np.array([p.co[:] for p in eye.data.vertices])
        uv = v[:, [0, 2]] / (2.02 * np.max(abs(v))) + 0.5
        uv[v[:, 1] > 0] = 0.01
        idx = np.empty(len(eye.data.loops), "i")
        eye.data.loops.foreach_get("vertex_index", idx)
        apply_image(eye, out / f"eye-{i}.png", uv[idx], f"Iris {i} • review")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 900
    scene.render.resolution_y = 1000
    scene.display.render_aa = "8"
    scene.display.shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("Portrait background")
    scene.world.color = (0.032, 0.041, 0.053)
    review_lighting(scene.display.shading)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.type = "SOLID"
                review_lighting(space.shading)
                space.overlay.show_overlays = False
                space.region_3d.view_distance = 3.35
                space.region_3d.view_rotation = (0.70710678, 0.70710678, 0, 0)
                space.region_3d.view_perspective = "ORTHO"
    cam = bpy.data.objects.new("Portrait camera", bpy.data.cameras.new("Portrait camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2.85
    pose(cam, 0)
    head.select_set(True)
    bpy.context.view_layer.objects.active = head
    target = out / "portrait-textured.blend"
    if target.exists():
        raise FileExistsError(target)
    bpy.ops.wm.save_as_mainfile(filepath=str(target), relative_remap=False)


def pose(cam, angle, z=-0.048):
    a = math.radians(angle)
    cam.location = (8 * math.sin(a), -8 * math.cos(a), z)
    cam.rotation_euler = (Vector((0, 0, z)) - cam.location).to_track_quat("-Z", "Y").to_euler()


def render(out, shots):
    scene = bpy.context.scene
    cam = scene.camera
    for name, angle in shots:
        pose(cam, angle)
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)


def matched(out, fit_path, ids):
    """Reuse the calibrated perspectives. Never write the inputs into the blend."""
    from mathutils import Matrix

    scene = bpy.context.scene
    cam = scene.camera
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "HORIZONTAL"
    basis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    conversion = np.diag([1, -1, -1])
    with np.load(fit_path) as f:
        for i in ids:
            w, h = map(int, f["size"][i])
            scene.render.resolution_x = w
            scene.render.resolution_y = h
            cam.data.lens = float(f["focal"][i]) * cam.data.sensor_width / w
            transform = np.eye(4)
            transform[:3, :3] = conversion @ f["R"][i] @ basis.T
            transform[:3, 3] = conversion @ f["t"][i]
            cam.matrix_world = Matrix(np.linalg.inv(transform))
            for prefix, kind in [("camera", "TEXTURE"), ("clay", "VERTEX")]:
                scene.display.shading.color_type = kind
                scene.render.filepath = str(out / f"{prefix}-{i}.png")
                bpy.ops.render.render(write_still=True)
    scene.display.shading.color_type = "TEXTURE"


if __name__ == "__main__":
    portrait, out, action, *args = sys.argv[sys.argv.index("--") + 1 :]
    if action not in ("create", "review", "verify", "orbit"):
        raise ValueError("Unknown action")
    out = Path(out).resolve()
    if action == "create":
        apply(out)
        bpy.ops.wm.open_mainfile(filepath=str(out / "portrait-textured.blend"), use_scripts=False)
    verify(Path(portrait), out)
    if action in ("create", "review"):
        render(out, [("front", 0), ("three-quarter", 35), ("opposite", -35), ("profile", 90)])
    if args:
        if action not in ("review", "create"):
            raise ValueError("Matched cameras are for stills only")
        ids = [int(s) for s in args[1:]]
        allowed = json.loads((Path(portrait) / "selection.json").read_bytes())["fit"]
        if not ids or not set(ids).issubset(allowed):
            raise ValueError("Request selected fit cameras only")
        matched(out, args[0], ids)
    if action == "orbit":
        (out / "frames").mkdir()
        render(out / "frames", [(f"frame{i:03}", 360 * i / 144) for i in range(144)])
