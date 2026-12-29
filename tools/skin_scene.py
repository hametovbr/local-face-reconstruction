"""Build the relighting rig and render comparisons in Cycles."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def camera(cam, angle=0, tilt=0, scale=2.78, center=(0, 0, -0.045)):
    a, t = math.radians(angle), math.radians(tilt)
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "AUTO"
    cam.data.ortho_scale = scale
    cam.location = Vector(center) + Vector(
        (8 * math.sin(a) * math.cos(t), -8 * math.cos(a) * math.cos(t), 8 * math.sin(t))
    )
    cam.rotation_euler = (Vector(center) - cam.location).to_track_quat("-Z", "Y").to_euler()
    if tilt == 90:
        cam.rotation_euler = (0, 0, 0)


def lights(scene, mode="studio"):
    def area(name, location, power, size, color):
        ob = bpy.data.objects.get(name)
        if ob is None:
            ob = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
            scene.collection.objects.link(ob)
        ob.data.energy = power
        ob.data.shape = "DISK"
        ob.data.size = size
        ob.data.color = color
        ob.location = location
        ob.rotation_euler = (-Vector(location)).to_track_quat("-Z", "Y").to_euler()

    side = -1 if mode in ("studio", "left") else 1
    profile = mode != "studio"
    area(
        "Skin | Key",
        (side * (4.4 if profile else 2.45), -2.6 if profile else -4.4, 1.9 if profile else 3.2),
        580 if profile else 495,
        2.1 if profile else 3.6,
        (1, 0.965, 0.925),
    )
    area("Skin | Fill", (-side * 3, -3.3, 1), 60 if profile else 172, 4.0, (0.78, 0.87, 1))
    area("Skin | Edge", (-side * 2.0, 1.9, 3.8), 245, 2.35, (0.84, 0.91, 1))
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.145, 0.165, 0.20, 1)


def setup(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 36
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.sample_clamp_indirect = 4.0
    scene.cycles.seed = 26
    scene.render.resolution_x = 800
    scene.render.resolution_y = 860
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.25
    camera(scene.camera)
    lights(scene)


def gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.get_devices()
    for kind in ["OPTIX", "CUDA"]:
        if any(d.type == kind for d in prefs.devices):
            prefs.compute_device_type = kind
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            scene.cycles.denoiser = "OPTIX" if kind == "OPTIX" else "OPENIMAGEDENOISE"
            break
    print("Cycles", scene.cycles.device, flush=True)
    scene.render.use_persistent_data = True


def render(scene, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def material(out):
    head = bpy.data.objects["Head"]
    orig = head.active_material
    orig.use_fake_user = True
    mat = orig.copy()
    mat.name = "Skin | Multiview"
    head.active_material = mat
    tree = mat.node_tree
    nodes = tree.nodes
    shader = nodes.get("Principled BSDF")
    shader.inputs["Subsurface Weight"].default_value = 0.21
    shader.inputs["Subsurface Scale"].default_value = 0.019
    shader.inputs["Subsurface Radius"].default_value = (1.0, 0.47, 0.26)
    shader.inputs["Specular IOR Level"].default_value = 0.28
    shader.inputs["IOR"].default_value = 1.42
    uv = next(n for n in nodes if n.type == "UVMAP")
    uv.location = (-1320, 0)
    nodes.remove(nodes.active)

    def tex(name, y):
        node = nodes.new("ShaderNodeTexImage")
        node.name = name
        node.label = name.title()
        node.location = (-1050, y)
        im = bpy.data.images.load(str(out / (name + ".png")))
        if name != "albedo":
            im.colorspace_settings.name = "Non-Color"
        im.pack()
        im.filepath = "//" + name + ".png"
        node.image = im
        tree.links.new(uv.outputs[0], node.inputs[0])
        return node

    color = tex("albedo", 630)
    tree.links.new(color.outputs[0], shader.inputs["Base Color"])
    tree.links.new(tex("roughness", 300).outputs[0], shader.inputs["Roughness"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.name = "Neural normals"
    normal.label = normal.name
    normal.uv_map = "Portrait"
    normal.location = (-690, -100)
    tree.links.new(tex("normal", -60).outputs[0], normal.inputs["Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.name = "Microrelief"
    bump.label = bump.name
    bump.location = (-375, -185)
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.00135
    tree.links.new(tex("height", -430).outputs[0], bump.inputs["Height"])
    tree.links.new(normal.outputs[0], bump.inputs["Normal"])
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    nodes.active = color
    return orig.name


def build(out, portrait):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from portrait_material import verify

    style = "hair" if bpy.data.objects.get("Short hair • illustrative") else "bare"
    target = out / (style + ".blend")
    if target.exists():
        raise FileExistsError(target)
    setup(bpy.context.scene)
    orig = material(out)
    bpy.context.scene.render.filepath = "//preview.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(target), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(target), use_scripts=False)
    verify(portrait, out / style)
    nodes = bpy.data.objects["Head"].active_material.node_tree.nodes
    for name in ["albedo", "height", "normal", "roughness"]:
        im = nodes[name].image
        if not im.packed_file or im.colorspace_settings.name != (
            "sRGB" if name == "albedo" else "Non-Color"
        ):
            raise ValueError(name)
    return orig


def review(out, orig, action):
    scene = bpy.context.scene
    gpu(scene)
    obj = bpy.data.objects["Head"]
    mat = obj.active_material
    cam = scene.camera
    scene.cycles.samples = 16
    if action == "orbit":
        scene.cycles.samples = 6
        scene.render.resolution_x = 540
        scene.render.resolution_y = 576
        for i in range(96):
            camera(cam, i * 360 / 96)
            render(scene, out / "frames" / f"{i:03}.png")
        return
    shots = [("front", 0, 0), ("quarter", 38, 0), ("reverse", -38, 0), ("side", 90, 0)]
    if action == "angles":
        for name, yaw, tilt in [
            (str(i), i, 0) for i in [-90, -75, -60, -45, -30, 30, 45, 60, 75, 180]
        ] + [("top", 0, 90), ("low", 35, -20)]:
            camera(cam, yaw, tilt)
            render(scene, out / "after" / (name + ".png"))
        return
    for label, m in [("after", mat), ("before", bpy.data.materials[orig])]:
        obj.active_material = m
        lights(scene)
        for name, yaw, tilt in shots:
            camera(cam, yaw, tilt)
            render(scene, out / label / (name + ".png"))
        for mode in ["left", "right"]:
            lights(scene, mode)
            camera(cam)
            render(scene, out / label / (mode + ".png"))
        camera(cam, 14, 0, 1.15, (0, -0.8, -0.091))
        scene.cycles.samples = 40
        render(scene, out / label / "detail.png")
        scene.cycles.samples = 16


if __name__ == "__main__":
    folder, portrait, action = sys.argv[-3:]
    folder = Path(folder).resolve()
    kind = "hair" if bpy.data.objects.get("Short hair • illustrative") else "bare"
    if action == "build":
        (folder / kind).mkdir()
        old = build(folder, Path(portrait))
        review(folder / kind, old, action)
    else:
        review(folder / kind, None, action)
