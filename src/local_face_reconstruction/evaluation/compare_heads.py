"""Blender-only visual regression. The reference never participates in fitting."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree


def extract(path):
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        body = next((k for k in ("Head", "Geometry") if k in src.objects), None)
        if body is None:
            raise ValueError("No compatible head")
        names = [body] + [k for k in ("Globe 0", "Globe 1", "Eye", "Eye.001") if k in src.objects]
        dst.objects = names
    scene = bpy.context.scene
    for ob in dst.objects:
        scene.collection.objects.link(ob)
        ob.hide_viewport = False
        ob.hide_set(False)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    origin = dst.objects[0].matrix_world.translation.copy()
    group = []
    for ob in dst.objects:
        obj = ob.evaluated_get(dg)
        mesh = bpy.data.meshes.new_from_object(obj, depsgraph=dg)
        mesh.transform(Matrix.Translation(-origin) @ obj.matrix_world)
        mesh.materials.clear()
        group.append(bpy.data.objects.new(ob.name + " evaluated", mesh))
    for ob in dst.objects:
        scene.collection.objects.unlink(ob)
    for ob in group:
        scene.collection.objects.link(ob)
    return group


def points(obj):
    a = np.empty(3 * len(obj.data.vertices), dtype="f")
    obj.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def tree(obj):
    bpy.context.view_layer.update()
    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())


def fit(group, sample):
    # Rigid point-to-plane ICP, common head axes and units, no scale or nonrigid warp.
    src = tree(group[0])
    x, y, z = sample.T
    sites = sample[(abs(x) < 0.57) & (y < -0.58) & (z > -0.84) & (z < 0.45)]
    sites = sites[:: max(1, len(sites) // 2600)]
    R = np.eye(3)
    t = np.zeros(3)
    for _ in range(22):
        query = sites @ R.T + t
        pairs = [src.find_nearest(p) for p in query]
        n = np.array([p[1][:] for p in pairs])
        q = np.array([p[0][:] for p in pairs])
        e = ((q - query) * n).sum(1)
        w = np.minimum(1, 0.018 / np.maximum(abs(e), 1e-8))
        J = np.column_stack([np.cross(query, n), n])
        d = np.linalg.lstsq(J * w[:, None], e * w, rcond=None)[0]
        angle = np.linalg.norm(d[:3])
        update = (
            np.eye(3)
            if angle < 1e-9
            else np.array(Matrix.Rotation(min(angle, 0.04), 3, d[:3].tolist()))
        )
        R = update @ R
        t = update @ t + np.clip(d[3:], -0.04, 0.04)
        if np.linalg.norm(d) < 1e-6:
            break
    transform = Matrix(R.tolist()).to_4x4()
    transform.translation = t
    for ob in group:
        ob.data.transform(transform.inverted())
    return {
        "angle_degrees": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) * 0.5, -1, 1)))),
        "translation": t.tolist(),
    }


def contour_errors(groups):
    # Compare horizontal extents of the lower face in registered head space.
    profiles = []
    for group in groups:
        obj = group[0]
        v = points(obj)
        edges = np.empty(len(obj.data.edges) * 2, dtype=np.int32)
        obj.data.edges.foreach_get("vertices", edges)
        pairs = edges.reshape(-1, 2)
        low, high = np.sort(v[pairs, 2], axis=1).T
        levels = []
        for h in np.arange(-0.92, -0.13, 0.02):
            i, j = pairs[(low <= h) & (high > h)].T
            f = (h - v[i, 2]) / (v[j, 2] - v[i, 2])
            section = v[i] + (v[j] - v[i]) * f[:, None]
            section = section[section[:, 1] < -0.19]
            if len(section) < 3:
                raise ValueError("Missing lower face")
            levels.append([section[:, 0].min(), section[:, 0].max(), section[:, 1].min()])
        profiles.append(np.array(levels))
    return {
        key: [
            np.percentile(abs(p[:, area] - profiles[0][:, area]), [50, 90]).tolist()
            for p in profiles[1:]
        ]
        for key, area in [("front", slice(0, 2)), ("profile", 2)]
    }


def compare(groups):
    # Sample the reference on a fixed frontal grid, using the first visible surface.
    reference = tree(groups[0][0])
    sites = []
    for z in np.arange(-1.03, 0.54, 0.009):
        for x in np.arange(-0.76, 0.76, 0.009):
            hit = reference.ray_cast((x, -2, z), (0, 1, 0), 1.81)[0]
            if hit is not None:
                sites.append(hit[:])
    sample = np.array(sites)
    if len(sample) < 5000:
        raise ValueError("Check head orientation and units")
    alignments = [fit(group, sample) for group in groups[1:]]
    x, _y, z = sample.T
    a = abs(x)
    regions = {
        "face": (z > -0.98) & (z < 0.45) & (a < 0.7),
        "cheeks": (a > 0.26) & (a < 0.68) & (z > -0.4) & (z < 0.01),
        "jaw": (a > 0.30) & (z < -0.44) & (z > -0.86),
        "chin": (a < 0.30) & (z < -0.72) & (z > -0.99),
        "eyes": (a > 0.12) & (a < 0.48) & (abs(z - 0.14) < 0.105),
        "lips": (a < 0.27) & (abs(z + 0.54) < 0.10),
        "nose": (a < 0.18) & (z > -0.39) & (z < 0.02),
    }
    results = {}
    for group in groups[1:]:
        bvh = tree(group[0])
        distance = np.array([bvh.find_nearest(p)[3] for p in sample])
        for name, mask in regions.items():
            results.setdefault(name, []).append(np.percentile(distance[mask], [50, 90]).tolist())
    regressions = [
        k
        for k, (old, new) in results.items()
        if new[0] > old[0] * 1.05 + 0.0005 or new[1] > old[1] * 1.05 + 0.0005
    ]
    return {
        "status": "review_required",
        "regions": results,
        "contours": contour_errors(groups),
        "review_regions": regressions,
        "rigid": alignments,
    }


def render(groups, out):
    scene = bpy.context.scene
    bpy.ops.object.camera_add(location=(0, -8, 0), rotation=(math.pi / 2, 0, 0))
    cam = bpy.context.object
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 7.62
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.62, 0.62, 0.62)
    scene.display.shading.background_type = "WORLD"
    scene.world = bpy.data.worlds.new("Review")
    scene.world.color = (0.055, 0.061, 0.071)
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 538
    scene.display.render_aa = "8"

    def frame(name, yaw, pitch=0):
        rotation = Matrix.Rotation(math.radians(pitch), 4, "X") @ Matrix.Rotation(
            math.radians(yaw), 4, "Z"
        )
        for index, group in enumerate(groups):
            for ob in group:
                ob.matrix_world = Matrix.Translation(((index - 1) * 2.52, 0, 0)) @ rotation
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)

    for angle in (0, -30, 30, -45, 45, -60, 60, -75, 75, -90, 90, 180):
        frame("yaw" + str(angle), angle)
    frame("above", 0, 25)
    frame("below", 0, -25)
    scene.display.shading.studio_light = "paint.sl"
    frame("alternate", 0)


def main(reference, baseline, candidate, out):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    groups = [extract(path) for path in (reference, baseline, candidate)]
    report = compare(groups)
    render(groups, out)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[-4:]))
