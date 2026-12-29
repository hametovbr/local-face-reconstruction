"""Exercise real MediaPipe and FFmpeg on the generated neutral template only."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def run(cli, store):
    ready = json.loads((store / "ready.json").read_bytes())
    ffmpeg = json.loads((store / "tools.json").read_bytes())["tools"]["ffmpeg"]["path"]
    front = store / "generated" / ready["generation"] / "front.png"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        media = base / "test media"
        media.mkdir()
        shutil.copyfile(front, media / "one.png")
        shutil.copyfile(front, media / "second.png")
        (media / "corrupt.jpg").write_bytes(b"synthetic invalid image")
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-nostdin",
                "-loop",
                "1",
                "-i",
                front,
                "-t",
                "2.5",
                "-r",
                "4",
                "-c:v",
                "ffv1",
                media / "copy.mkv",
            ],
            check=True,
        )
        dest = base / "output"
        args = [cli, "scan", "--store", store, "--input", media, "--out", dest]
        summary = json.loads(subprocess.check_output(args))
        check(
            summary["files"] == 4 and summary["video_frames"] == 3,
            "Missing sources or wrong sampling interval",
        )
        check(summary["sources"].get("decode_failure") == 1, "Bad image was lost")
        check(summary["sources"].get("duplicate_file") == 1, "Duplicate counted as a new source")
        check(
            summary["selected"] == {"fit": 1, "development": 0, "evaluation": 0},
            "Cross-media duplicates leaked",
        )
        check((dest / "fit/contact.jpg").is_file(), "Missing review sheet")
        second = subprocess.run(args, capture_output=True, check=False)
        check(second.returncode == 8, "Existing output was not protected")
        print("PASS - neutral image, duplicate file, repeated video and failed decode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portrait", required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    run(args.portrait, args.store)
