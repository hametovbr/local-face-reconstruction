"""Add reversible material detail to a copy of the previous skin scene."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portrait_material import verify
from skin_scene import camera, gpu, lights, render, review, setup


def add_detail(folder):
    head = bpy.data.objects["Head"]
    orig = head.active_material
    orig.use_fake_user = True
    mat = orig.copy()
    mat.name = "Skin | Multilight detail"
    head.active_material = mat
    tree = mat.node_tree
    nodes = tree.nodes

    def load(node, name):
        im = bpy.data.images.load(str(folder / (name + ".png")))
        if name != "diffuse":
            im.colorspace_settings.name = "Non-Color"
        im.pack()
        im.filepath = "//" + name + ".png"
        node.image = im
        node.label = name.title()

    for key, name in [("albedo", "diffuse"), ("height", "relief"), ("roughness", "finish")]:
        load(nodes[key], name)
    bump = nodes["Microrelief"]
    bump.label = "Multi-light relief"
    bump.inputs["Strength"].default_value = 0.71
    bump.inputs["Distance"].default_value = 0.00156
    bump.location = (-600, -320)
    nodes["Neural normals"].inputs["Strength"].default_value = 1.12
    pores = nodes.new("ShaderNodeTexImage")
    pores.location = (-1040, -790)
    load(pores, "pores")
    tree.links.new(nodes["height"].inputs[0].links[0].from_socket, pores.inputs[0])
    prior = nodes.new("ShaderNodeBump")
    prior.name = "Pore prior"
    prior.label = "Pore prior | optional"
    prior.location = (-295, -350)
    prior.inputs["Strength"].default_value = 0.52
    prior.inputs["Distance"].default_value = 0.0018
    tree.links.new(pores.outputs[0], prior.inputs["Height"])
    tree.links.new(bump.outputs[0], prior.inputs["Normal"])
    shader = nodes["Principled BSDF"]
    shader.inputs["Subsurface Weight"].default_value = 0.26
    shader.inputs["Specular IOR Level"].default_value = 0.34
    tree.links.new(prior.outputs[0], shader.inputs["Normal"])
    nodes.active = nodes["albedo"]
    return orig.name


def build(folder, portrait):
    kind = "hair" if bpy.data.objects.get("Short hair • illustrative") else "bare"
    path = folder / (kind + ".blend")
    if path.exists():
        raise FileExistsError(path)
    out = folder / kind
    out.mkdir()
    setup(bpy.context.scene)
    orig = add_detail(folder)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    verify(portrait, out)
    obj = bpy.data.objects["Head"]
    mat = obj.active_material
    nodes = mat.node_tree.nodes
    if not all(node.image.packed_file for node in nodes if node.type == "TEX_IMAGE"):
        raise ValueError("Missing map")
    review(out, orig, "build")
    if kind == "bare":
        return
    s = bpy.context.scene
    gpu(s)
    lights(s, "left")
    camera(s.camera, -20, 0, 0.62, (-0.275, -0.795, -0.14))
    s.cycles.samples = 64
    s.cycles.use_denoising = True
    render(s, out / "cheek-before.png")
    obj.active_material = mat
    render(s, out / "cheek-full.png")
    nodes["Pore prior"].inputs["Strength"].default_value = 0
    render(s, out / "cheek-measured.png")
    nodes["Microrelief"].inputs["Strength"].default_value = 0
    render(s, out / "cheek-flat.png")


if __name__ == "__main__":
    build(*map(Path, sys.argv[-2:]))
