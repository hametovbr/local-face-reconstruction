"""Create a removable short hairstyle for spatial review in Blender."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portrait_material import matched, render, verify


def unit(d):
    return d / np.maximum(np.linalg.norm(d, axis=1)[:, None], 1e-8)


def gate(u, a, b):
    v = np.clip((u - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def groom(portrait, trace, count, *, swept=False):
    rng = np.random.default_rng(411)
    with np.load(portrait / "shape.npz") as data:
        v, q = data["v"], data["q"]
        if swept:
            v = data["pre_skull"]
        # The hairstyle is a static object. Keep both roots and the thin
        # scalp beneath them off any face moved by the ear shape key.
        moving = np.zeros(len(v), dtype=bool)
        if "ear_layer" in data:
            moving = np.any(data["ear_layer"] != data["lower"], axis=1)
    with np.load(trace / "trace.npz") as fit:
        a, line, color = fit["angles"], fit["line"], fit["color"]
    # Interpolate the forehead. The sides and nape are a styling choice.
    tail = np.array([1.23, 1.31, 1.365, 1.45, 1.57, 1.72, 1.90, 2.01, 2.12, 2.28, 2.53, 2.83, 3.15])
    height = np.array(
        [0.27, 0.125, -0.04, 0.02, 0.168, 0.206, 0.15, -0.035, -0.26, -0.499, -0.567, -0.62, -0.64]
    )
    angles = np.r_[-tail[::-1], a, tail]
    heights = np.r_[height[::-1], line - 0.035, height]

    if swept:
        heights[len(tail) : -len(tail)] = line - 0.042

    def margin(points):
        x, y, z = points.T
        theta = np.arctan2(x, z)
        border = np.interp(theta, angles, heights)
        # Exclude the helix, the face, and the neck below the anatomical nape.
        distance = y - border
        distance = np.minimum(
            distance, 0.765 - abs(x) + gate(y, 0.197, 0.44) * 0.17 + gate(z, -0.04, 0.135) * 0.12
        )
        distance = np.minimum(
            distance, np.maximum(y + 0.001, -z - 0.345) + gate(z, 0.0, 0.22) * 0.21
        )
        if swept:
            distance += 0.009 * np.sin(32 * theta + 1.1) + 0.004 * np.cos(67 * theta)
        return distance

    tris = q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    p0, p1, p2 = v[tris].transpose(1, 0, 2)
    raw = np.cross(p1 - p0, p2 - p0)
    normals = np.zeros_like(v)
    for col in tris.T:
        np.add.at(normals, col, raw)
    normals = unit(normals)
    area = np.linalg.norm(raw, axis=1) * 0.5
    support = (margin(v)[tris].max(1) > -0.06) & (v[tris, 1].mean(1) > -0.72)
    support &= ~moving[tris].any(1)
    area *= support
    samples = rng.choice(len(area), size=count, p=area / area.sum())
    faces = tris[samples]
    bary = rng.exponential(1, (count, 3))
    bary /= bary.sum(1, keepdims=True)
    roots = (v[faces] * bary[:, :, None]).sum(1)
    near = margin(roots)
    phase = np.sin(roots[:, 0] * 94 + roots[:, 1] * 25) + np.cos(roots[:, 2] * 149)
    edge = gate(near + 0.007 * phase, -0.043, 0.121)
    mask = rng.random(count) < edge
    roots = roots[mask]
    normal = unit((normals[faces[mask]] * bary[mask, :, None]).sum(1))
    edge = edge[mask]
    n = len(roots)
    x, y, z = roots.T
    crown = gate(y, 0.33, 1.00)
    back = gate(z, 0.46, -0.70)
    # A gentle backwards sweep turns down at the occiput. Taper the ends.
    axis = np.column_stack(
        [-0.14 * x + 0.15 * crown + 0.065 * np.sin(21 * z + 5 * x), 0.58 - 1.6 * back, -np.ones(n)]
    )
    if swept:
        # Flow backwards over the crown and taper down behind each ear.
        crest = gate(y, 0.49, 0.89) * gate(z, -0.53, 0.39)
        axis[:, 0] += crest * (0.37 + 0.17 * np.sin(10 * z + 6 * x)) + 0.06 * np.sin(
            47 * x + 16 * y
        )
        axis[:, 1] += 0.3 * crest - 0.38 * gate(y, 0.51, 0.15)
        axis[:, 2] -= 0.18 * np.cos(35 * x + 12 * y)
    axis += rng.normal(0, 0.125 if swept else 0.177, (n, 3))
    tangent = unit(axis - (normal * axis).sum(1)[:, None] * normal)
    across = unit(np.cross(normal, tangent))
    twist = rng.normal(0, 0.43, n)
    side = across * np.cos(twist[:, None]) + normal * np.sin(twist[:, None])
    length = (
        (0.049 + 0.065 * crown + 0.009 * back)
        * (0.61 + edge * 0.39)
        * np.clip(rng.normal(1, 0.21, n), 0.48, 1.6)
    )
    thickness = (
        (0.0032 + 0.0008 * crown)
        * np.clip(rng.normal(1, 0.22, n), 0.49, 1.46)
        * (0.41 + 0.59 * edge)
    )
    elevation = (
        (0.013 + 0.018 * crown) * (0.48 + edge * 0.52) * np.clip(rng.normal(1, 0.31, n), 0.22, 1.82)
    )
    wave = rng.normal(0.0, 0.0048, n)
    if swept:
        lock = 0.5 + 0.5 * np.sin(71 * x + 5 * np.sin(7 * y) + 10 * z)
        length *= 0.89 + crest * (0.86 + 0.32 * lock) + 0.14 * crown
        elevation = np.minimum(elevation, 0.035) * (
            0.84 + crest * (0.86 + 0.44 * lock) + 0.05 * crown
        )
        thickness *= 0.63 + 0.06 * lock
        wave += 0.009 * crest * np.sin(44 * x + 15 * y)
    sections = np.array([0, 0.33, 0.72, 1])
    u = sections[None, :]
    along = length[:, None] * u
    away = elevation[:, None] * (1 - (1 - u) ** 2) - 0.32 * along**2 + 0.00032
    path = (
        roots[:, None, :]
        + tangent[:, None, :] * along[:, :, None]
        + normal[:, None, :] * away[:, :, None]
    )
    path += across[:, None, :] * (np.sin(u * 2.7) * wave[:, None])[:, :, None]
    if swept:
        path += normal[:, None, :] * (np.sin(u * np.pi) * elevation[:, None] * 0.16)[:, :, None]
    half_width = 0.5 * thickness[:, None] * np.array([0.85, 1, 0.65, 0.045])
    off = side[:, None, :] * half_width[:, :, None]
    xyz = np.stack([path - off, path + off], axis=2).reshape(-1, 3)
    xyz = (xyz[:, [0, 2, 1]] * [1, -1, 1]).astype("f")
    quads = (
        np.arange(n, dtype="i")[:, None, None] * 8
        + np.array([[[0, 2, 3, 1], [2, 4, 5, 3], [4, 6, 7, 5]]], dtype="i")
    ).reshape(-1, 4)
    # A thin base following the scalp supplies the density under short strands.
    # It shares the preview object, so hiding that object restores the clean head.
    h = margin(v)
    # Prevent a visible edge at the transition into the forehead. Reuse
    # the low-frequency light falloff of the neutral portrait.
    h = np.minimum(h, np.maximum(v[:, 1] - 0.175, v[:, 2] - 0.01) + gate(-v[:, 2], 0.30, 0.55))
    scalp = (h[q].max(1) > -0.047) & (v[q, 1].mean(1) > -0.77)
    selected = q[scalp & ~moving[q].any(1)]
    used, face_ids = np.unique(selected, return_inverse=True)
    under = v[used] + 0.00048 * normals[used]
    base_light = (
        gate(under[:, 1], 0.10, 0.65)
        * np.exp(-((under[:, 0] / 0.56) ** 2))
        * gate(under[:, 2], 0.08, 0.56)
    )
    base_uv = gate(h[used], -0.032, 0.125) * (0.86 + 0.14 * gate(under[:, 1], 0.25, 0.78))
    quads = np.vstack([quads, face_ids.reshape(-1, 4).astype("i") + len(xyz)])
    xyz = np.vstack([xyz, (under[:, [0, 2, 1]] * [1, -1, 1]).astype("f")])
    mesh = bpy.data.meshes.new("Tapered strands")
    mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.loops.add(4 * len(quads))
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(quads) * 4, 4, dtype="i"))
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    obj = bpy.data.objects.new("Short hair • illustrative", mesh)
    bpy.context.collection.objects.link(obj)
    shader = bpy.data.materials.new("Hair • sampled tone")
    bsdf = shader.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.65
    shader.diffuse_color = (*(color / 255) ** 2.2, 1)
    # A compact packed strand palette also displays in textured solid mode.
    pal = bpy.data.images.new("Short hair palette", width=256, height=64, alpha=False)
    col = (color * 0.715 + [1, 5, 7]) * np.linspace(0.48, 1.91, 256)[:, None]
    with np.load(trace / "trace.npz") as attrs:
        skin = attrs["skin"]
    density = np.vstack(
        [
            np.linspace(skin + light * np.array([22, 28, 32]), color * 0.59 + [0, 3, 6], 256)
            for light in np.linspace(0, 1, 32)
        ]
    )
    palette = np.vstack([np.tile(col, (32, 1)), density])
    pal.pixels.foreach_set(
        np.column_stack([np.clip(palette / 255, 0, 1), np.ones(len(palette))]).astype("f").ravel()
    )
    pal.pack()
    tex = shader.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = pal
    tex.location = (-390, 300)
    shader.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    shader.node_tree.nodes.active = tex
    if swept:
        # The lower half of the palette is for strands. Fade the undercoat
        # through actual transparency rather than approximating lit skin.
        nodes = shader.node_tree.nodes
        links = shader.node_tree.links
        uvnode = nodes.new("ShaderNodeUVMap")
        uvnode.uv_map = "Strands"
        coords = nodes.new("ShaderNodeSeparateXYZ")
        links.new(uvnode.outputs[0], coords.inputs[0])

        def math_node(op, first, second):
            node = nodes.new("ShaderNodeMath")
            node.operation = op
            links.new(first, node.inputs[0])
            if isinstance(second, float):
                node.inputs[1].default_value = second
            else:
                links.new(second, node.inputs[1])
            return node.outputs[0]

        strand = math_node("LESS_THAN", coords.outputs[1], 0.5)
        fade = math_node("MULTIPLY", math_node("SUBTRACT", coords.outputs[0], 0.18), 1.53)
        links.new(math_node("MAXIMUM", strand, fade), bsdf.inputs["Alpha"])
        bsdf.inputs["Roughness"].default_value = 0.53
        bsdf.inputs["Specular IOR Level"].default_value = 0.26
        for j, node in enumerate([uvnode, coords, *[n for n in nodes if n.type == "MATH"]]):
            node.location = (-1410 + 200 * j, -200 - 230 * (j % 2))
    mesh.materials.append(shader)
    tone = np.clip(rng.normal(0.285, 0.139, n) + 0.053 * np.sin(32 * x + 3 * z), 0.025, 0.84)
    t = np.clip(tone[:, None] + np.array([-0.112, -0.02, 0.051, 0.097]), 0.02, 0.965)
    uv = np.column_stack([np.repeat(t.ravel(), 2), np.full(8 * n, 0.25)]).astype("f")
    uv = np.vstack(
        [
            uv,
            np.column_stack([(0.5 + 255 * base_uv) / 256, (32.5 + 31 * base_light) / 64]).astype(
                "f"
            ),
        ]
    )
    mesh.uv_layers.new(name="Strands").data.foreach_set("uv", uv[quads].ravel())
    mesh.update()
    print("Hair preview strands", n, "scalp area", area.sum(), flush=True)


if __name__ == "__main__":
    folder, trace, output, cameras = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(output).resolve()
    out.mkdir(parents=True)
    groom(Path(folder), Path(trace), 95000)
    target = out / "short-hair.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(target), relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(target), use_scripts=False)
    verify(Path(folder), out)
    render(
        out,
        [("front", 0), ("three-quarter", 35), ("opposite", -35), ("profile", 90), ("back", 180)],
    )
    matched(out, cameras, json.loads((Path(folder) / "selection.json").read_bytes())["fit"])
