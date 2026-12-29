"""Offline media worker. Run in the qualified inference environment."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pillow_heif
from PIL import Image, ImageOps, UnidentifiedImageError


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def samples(path, ffmpeg, out):
    pattern = out / "%07d.png"
    # Select on source time. Do not synthesize constant-rate timestamps.
    vf = r"select=isnan(prev_selected_t)+gte(t-prev_selected_t\,1),showinfo,scale=min(1280\,iw):min(1280\,ih):force_original_aspect_ratio=decrease"
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-vf",
            vf,
            "-vsync",
            "0",
            "-threads",
            "1",
            pattern,
        ],
        capture_output=True,
        timeout=900,
        check=False,
    )
    times = re.findall(rb"showinfo[^\n]*\]\s*n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", proc.stderr)
    bases = set(re.findall(rb"showinfo[^\n]*config in time_base:\s*(\d+)/(\d+)", proc.stderr))
    files = sorted(out.glob("*.png"))
    if proc.returncode or len(bases) != 1 or not times or len(times) != len(files):
        raise ValueError("video_decode")
    num, den = map(int, bases.pop())
    if min(num, den) <= 0:
        raise ValueError("video_time_base")
    for i, ((idx, pts), file) in enumerate(zip(times, files, strict=True)):
        if int(idx) != i:
            raise ValueError("video_order")
        with Image.open(file) as im:
            yield im.convert("RGB"), {"pts": int(pts), "time_base": [num, den], "ordinal": i}


def features(im, detector, folder, record):
    pixels = np.ascontiguousarray(im, dtype=np.uint8)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    record.update(
        size=list(im.size), fingerprint=np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
    )
    detected = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    count = len(detected.face_landmarks)
    record["faces"] = count
    if count != 1:
        record["reason"] = "ambiguous_faces" if count else "no_face"
        return
    xy = np.array([(p.x * im.width, p.y * im.height) for p in detected.face_landmarks[0][:468]])
    if xy.shape != (468, 2) or not np.isfinite(xy).all():
        raise RuntimeError("landmark contract")
    x, y = np.maximum(0, xy.min(0).astype(int))
    u, v = np.minimum(im.size, np.ceil(xy.max(0)).astype(int))
    if min(u - x, v - y) < 80:
        record["reason"] = "small_face"
        return
    patch = cv2.resize(gray[y:v, x:u], (160, 160), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(patch, cv2.CV_32F).var())
    clipped = float(((patch < 8) | (patch > 248)).mean())
    contrast = float(patch.std())
    blend = {s.category_name: s.score for s in detected.face_blendshapes[0]}
    expression = max(
        blend[k]
        for k in ("jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight")
    )
    rot = detected.facial_transformation_matrixes[0][:3, :3]
    yaw = float(np.degrees(np.arctan2(rot[0, 2], rot[2, 2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-rot[1, 2], -1, 1))))
    visible = float(((xy >= 0) & (xy < im.size)).all(axis=1).mean())
    score = (
        min((v - y) / 450, 1) * 0.25
        + min(sharp / 450, 1) * 0.25
        + min(contrast / 45, 1) * 0.15
        + (1 - clipped) * 0.15
        + (1 - expression) * 0.2
    ) * visible
    record.update(
        yaw=round(yaw, 2),
        pitch=round(pitch, 2),
        focus=round(sharp, 2),
        clipped=round(clipped, 4),
        expression=round(expression, 4),
        visible=round(visible, 4),
        score=round(float(score), 5),
    )
    if visible < 0.90 or clipped > 0.45 or sharp < 10 or expression > 0.85:
        record["reason"] = "low_quality"
        return
    im.save(folder / (record["id"] + ".png"))
    (folder / (record["id"] + ".json")).write_text(
        json.dumps(xy.round(4).tolist(), allow_nan=False), encoding="ascii"
    )


def observe(root, folder, model, ffmpeg):
    pillow_heif.register_heif_opener()
    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        num_faces=4,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    records = []
    seen = set()
    with vision.FaceLandmarker.create_from_options(opts) as detector:
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or path.is_junction():
                raise RuntimeError("linked source")
            if not path.is_file():
                continue
            key = sha(path)
            item = {"source": key, "relative": path.relative_to(root).as_posix(), "views": []}
            records.append(item)
            if key in seen:
                item["reason"] = "duplicate_file"
                continue
            seen.add(key)
            suffix = path.suffix.lower()

            def add(im, metadata, key=key, item=item):
                r = {"id": key + "_" + str(len(item["views"])), **metadata}
                features(im, detector, folder, r)
                item["views"].append(r)

            try:
                if suffix in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
                    item["kind"] = "video"
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        for frame, stamp in samples(path, ffmpeg, Path(tmp)):
                            add(frame, stamp)
                elif suffix in (
                    ".jpeg",
                    ".jpg",
                    ".png",
                    ".heic",
                    ".heif",
                    ".webp",
                    ".tiff",
                    ".bmp",
                ):
                    item["kind"] = "still"
                    with Image.open(path) as raw:
                        item["original_size"] = list(raw.size)
                        exif = raw.getexif()
                        item["orientation"] = exif.get(274, 1)
                        fields = exif.get_ifd(34665)
                        date = fields.get(36867) or exif.get(306)
                        if date:
                            try:
                                item["captured"] = datetime.strptime(  # noqa: DTZ007 - EXIF local capture time
                                    str(date), "%Y:%m:%d %H:%M:%S"
                                ).isoformat()
                            except ValueError:
                                pass
                        im = ImageOps.exif_transpose(raw).convert("RGB")
                        im.thumbnail((1280, 1280))
                        add(im, {})
                else:
                    item["reason"] = "unsupported"
            except (UnidentifiedImageError, ValueError, subprocess.TimeoutExpired):
                item["reason"] = "decode_failure"
                item["views"] = []
            if sha(path) != key:
                raise RuntimeError("source changed")
    (folder / "observations.json").write_text(
        json.dumps(records, allow_nan=False), encoding="ascii"
    )


def sheets(root):
    from PIL import ImageDraw

    for role in ("fit", "development", "evaluation"):
        folder = root / role
        rows = json.loads((folder / "views.json").read_bytes())["views"]
        if not rows:
            continue
        canvas = Image.new("RGB", (5 * 180, ((len(rows) + 4) // 5) * 210), "#202630")
        pen = ImageDraw.Draw(canvas)
        for i, row in enumerate(rows):
            x, y = i % 5 * 180, i // 5 * 210
            with Image.open(folder / (row["id"] + ".png")) as photo:
                photo.thumbnail((176, 180))
                canvas.paste(photo, (x + 90 - photo.width // 2, y))
            pen.text(
                (x + 5, y + 183),
                f"{i + 1:02d}   {row['yaw']:+.0f} deg   {row['score']:.2f}",
                fill="white",
            )
        canvas.save(folder / "contact.jpg", quality=90)


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        sheets(Path(sys.argv[2]))
    else:
        observe(*map(Path, sys.argv[1:]))
