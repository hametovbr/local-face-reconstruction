"""Run with Blender's Python. This module has no dependency on the external environment."""

import json
import math
import sys
from pathlib import Path


def build(surface, target):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    points = [(x, -z, y) for x, y, z in surface["vertices"]]
    mesh = bpy.data.meshes.new("Surface")
    mesh.from_pydata(points, [], surface["faces"])
    mesh.update()
    if mesh.validate():
        raise ValueError("Surface needed a repair")
    obj = bpy.data.objects.new("Head", mesh)
    scene.collection.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mat = bpy.data.materials.new("Clay")
    mat.diffuse_color = (0.40, 0.61, 0.68, 1)
    mat.roughness = 0.65
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    shader.inputs["Roughness"].default_value = mat.roughness
    mesh.materials.append(mat)

    center = sum((v.co for v in mesh.vertices), Vector((0, 0, 0))) / len(mesh.vertices)
    radius = max((v.co - center).length for v in mesh.vertices)

    def place(item, offset):
        scene.collection.objects.link(item)
        item.location = center + Vector(offset) * radius
        item.rotation_euler = (center - item.location).to_track_quat("-Z", "Y").to_euler()

    data = bpy.data.cameras.new("Review")
    data.type = "ORTHO"
    data.ortho_scale = 2.5 * radius
    camera = bpy.data.objects.new("Camera", data)
    place(camera, (3, -5, 1.3))
    scene.camera = camera
    for name, position, power, color in [
        ("Key", (-3, -4, 4), 550, (1.0, 0.91, 0.76)),
        ("Fill", (4, -2, 1), 155, (0.6, 0.8, 1.0)),
        ("Rim", (1, 3, 3), 700, (0.62, 0.85, 1.0)),
    ]:
        light = bpy.data.lights.new(name, "AREA")
        light.energy = power * radius**2
        light.color = color
        light.size = 3 * radius
        place(bpy.data.objects.new(name, light), position)
    scene.world = bpy.data.worlds.new("Studio")
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.018, 0.026, 0.045, 1)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//preview.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(target))


def inspect(source, output, expected):
    import bpy
    from mathutils.bvhtree import BVHTree

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    obj = bpy.data.objects["Head"]
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(graph).data
    points = [tuple(obj.matrix_world @ v.co) for v in mesh.vertices]
    if not all(math.isfinite(x) for p in points for x in p):
        raise ValueError("Nonfinite coordinates")
    # Transform the reopened mesh back to the head frame. Bounding boxes alone
    # cannot catch a swapped pair of vertices or a sign error on a symmetric input.
    max_error = max(
        math.dist((x, z, -y), v) for (x, y, z), v in zip(points, expected["vertices"], strict=True)
    )
    topology_matches = all(
        list(face.vertices) == indices
        for face, indices in zip(mesh.polygons, expected["faces"], strict=True)
    )
    incidence = [0] * len(mesh.edges)
    for loop in mesh.loops:
        incidence[loop.edge_index] += 1
    tree = BVHTree.FromObject(obj, graph)
    pairs = sum(
        1
        for a, b in tree.overlap(tree)
        if a < b and set(mesh.polygons[a].vertices).isdisjoint(mesh.polygons[b].vertices)
    )
    width, depth, height = [max(axis) - min(axis) for axis in zip(*points, strict=True)]
    report = {
        "schema": "mesh_audit.v1",
        "vertices": len(points),
        "faces": len(mesh.polygons),
        "dimensions_head": [width, height, depth],
        "max_vertex_error": max_error,
        "topology_matches": topology_matches,
        "boundary_edges": incidence.count(1),
        "loose_edges": incidence.count(0),
        "nonmanifold_edges": sum(i > 2 for i in incidence),
        "zero_area_faces": sum(not (f.area > 0 and math.isfinite(f.area)) for f in mesh.polygons),
        "intersection_pairs": pairs,
        "blender": bpy.app.version_string,
    }
    scene = bpy.context.scene
    scene.render.filepath = str(output / "preview.png")
    bpy.ops.render.render(write_still=True)
    (output / "audit.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


def main():
    job = Path(sys.argv[sys.argv.index("--") + 1])
    spec = json.loads(job.read_text(encoding="utf-8"))
    if spec["schema"] != "scene-job.v1":
        raise ValueError("Unknown job version")
    source = Path(spec["input"])
    output = Path(spec["output"])
    if spec["operation"] == "build":
        build(json.loads(source.read_text(encoding="utf-8")), output / "head.blend")
    elif spec["operation"] == "inspect":
        inspect(source, output, json.loads(Path(spec["expected_mesh"]).read_text(encoding="utf-8")))
    else:
        raise ValueError("Unknown operation")


if __name__ == "__main__":
    main()
