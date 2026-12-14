"""Build a neutral cage from the pinned MakeHuman assets, in an external interpreter."""

import hashlib
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        return {
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }[module, name]


def convert(root, out):
    def read(name):
        with (root / (name + ".pkl")).open("rb") as stream:
            return ArraysOnly(stream, encoding="latin1").load()

    basis = read("bfm_noneck_v3")
    stats = read("param_mean_std_62d_120x120")
    tri = read("tri")
    arrays = {k: basis[k] for k in ("u", "w_shp", "w_exp", "keypoints")}
    arrays.update(mean=stats["mean"], std=stats["std"], tri=tri)
    n = arrays["u"].size
    if (
        arrays["mean"].size != 62
        or arrays["std"].size != 62
        or arrays["w_shp"].shape[0] != n
        or arrays["w_exp"].shape[0] != n
        or tri.min() < 0
        or tri.max() >= n // 3
        or not all(np.isfinite(v).all() for v in arrays.values())
    ):
        raise ValueError("Invalid 3DDFA basis")
    np.savez(out / "basis.npz", **arrays)


def cage(root):
    vertices, uv, faces, corners = [], [], [], []
    eyes = {"joint-l-eye": set(), "joint-r-eye": set()}
    group = ""
    for line in (root / "base.obj").read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            vertices.append(list(map(float, p[1:4])))
        if p[0] == "vt":
            uv.append(list(map(float, p[1:3])))
        if p[0] == "g":
            group = p[1]
        if p[0] == "f":
            ids = [int(t.split("/")[0]) - 1 for t in p[1:]]
            if group in eyes:
                eyes[group].update(ids)
            if group == "body" and min(vertices[i][1] for i in ids) > 5.95:
                faces.append(ids)
                corners.append([int(t.split("/")[1]) - 1 for t in p[1:]])
    points = np.array(vertices) - [0, 7.22, 0.60]
    source, indices = np.unique(faces, return_inverse=True)
    delta = np.zeros_like(points)
    for line in (root / "male.target").read_text().splitlines():
        p = line.split()
        if p and p[0].isdigit():
            delta[int(p[0])] = list(map(float, p[1:4]))
    v = points[source]
    edges = np.sort(
        np.stack([np.asarray(faces), np.roll(faces, 1, axis=1)], axis=-1).reshape(-1, 2), axis=1
    )
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    neck = np.searchsorted(source, np.unique(pairs[counts == 1]))
    if len(neck) != 50:
        raise ValueError("Unexpected neck boundary")
    v[neck, 1] = -1.30
    distance, mirror = cKDTree(v).query(v * [-1, 1, 1])
    if distance.max() > 0.005 or not np.array_equal(mirror[mirror], np.arange(len(v))):
        raise ValueError(f"Unmatched symmetry {distance.max()}")
    return {
        "vertices": v,
        "faces": indices.reshape(-1, 4),
        "source": source,
        "neck": neck,
        "uv": np.array(uv)[corners],
        "mirror": mirror,
        "morph": delta[source],
        "eyes": np.array([points[list(ids)].mean(0) for ids in eyes.values()]),
    }


def anchors(data, root, out):
    import mediapipe as mp

    v = data["vertices"]
    f = data["faces"]
    triangles = np.vstack([f[:, [0, 1, 2]], f[:, [2, 3, 0]]])
    a, b, c = v[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    vertex = np.zeros_like(v)
    for col in triangles.T:
        np.add.at(vertex, col, normals)
    vertex /= np.maximum(np.linalg.norm(vertex, axis=1, keepdims=True), 1e-10)
    screen = v[:, :2] * [184, -184] + 256
    image = np.full((512, 512), 48, np.uint8)
    depth = np.full(image.shape, -np.inf)
    ids = np.full(image.shape, -1, int)
    weights = np.zeros((*image.shape, 3))
    for k in np.flatnonzero(normals[:, 2] > 0):
        face = triangles[k]
        xy = screen[face]
        x, y = np.maximum(0, np.floor(xy.min(0)).astype(int))
        u, w = np.minimum(511, np.ceil(xy.max(0)).astype(int))
        j, i = np.mgrid[y : w + 1, x : u + 1].reshape(2, -1)
        bary = np.linalg.solve(np.vstack([xy.T, np.ones(3)]), np.array([i, j, np.ones(len(i))])).T
        z = bary @ v[face, 2]
        ok = (bary.min(1) >= -1e-7) & (z > depth[j, i])
        i, j = i[ok], j[ok]
        depth[j, i] = z[ok]
        weights[j, i] = bary[ok]
        ids[j, i] = k
        image[j, i] = np.clip(72 + 153 * (bary[ok] @ vertex[face] @ [-0.3, 0.5, 0.8]), 25, 250)
    cv2.imwrite(str(out / "front.png"), image)
    with mp.tasks.vision.FaceLandmarker.create_from_model_path(
        str(root / "face_landmarker.task")
    ) as task:
        result = task.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        )
    if not result.face_landmarks:
        raise ValueError("No face on generic template")
    pts = np.array([(p.x, p.y) for p in result.face_landmarks[0][:468]]) * 512
    y, x = np.where(ids >= 0)
    d, idx = cKDTree(np.c_[x, y]).query(pts)
    if len(pts) != 468 or d.max() > 18:
        raise ValueError(f"Projection error {d.max()}")
    i, j = x[idx], y[idx]
    data.update(anchors=triangles[ids[j, i]], barycentric=weights[j, i], projection_error=d)
    # Regions follow the neutral surface, including its nonvisible paired side.
    from_landmarks = (v[data["anchors"]] * data["barycentric"][:, :, None]).sum(1)
    groups = {
        "eyelids": [33, 133, 159, 145, 263, 362, 386, 374],
        "lips": [61, 291, 13, 14, 0, 17, 78, 308, 37, 267, 84, 314],
        "nose": [1, 2, 4, 5, 6, 98, 327, 168, 195],
    }
    for name, ids_group in groups.items():
        distances = cKDTree(from_landmarks[ids_group]).query(v)[0]
        data[name] = np.minimum(distances, distances[data["mirror"]]) < 0.095
        if not data[name].any():
            raise ValueError("Empty region")
    if not np.allclose(data["barycentric"].sum(1), 1):
        raise ValueError("Invalid binding")


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    convert(root, out)
    data = cage(root)
    anchors(data, root, out)
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Invalid array")
    np.savez(out / "bindings.npz", **data)
    surface = {
        "schema": "surface.v1",
        "frame": "head",
        "vertices": data["vertices"].tolist(),
        "faces": data["faces"].tolist(),
    }
    (out / "mesh.json").write_text(json.dumps(surface), encoding="ascii")
    print(
        json.dumps(
            {
                "vertices": len(data["vertices"]),
                "faces": len(data["faces"]),
                "topology": hashlib.sha256(data["faces"].astype("<i4").tobytes()).hexdigest(),
                "anchors": len(data["anchors"]),
                "max_snap_px": float(data["projection_error"].max()),
            }
        )
    )
