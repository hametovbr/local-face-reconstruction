# Preparing private views

Run `portrait scan` after [model qualification](model-licenses.md). Point the command at a folder of originals belonging to one consenting person. Use a new private destination outside the checkout, model store and originals.

```powershell
$cli = '.venv/Scripts/portrait.exe'
& $cli scan --store $store --input $originals --out $newScan
```

The coordinator checks the full installation before processing media. A separate local worker decodes images using Pillow with HEIF support, applies orientation and resizes proportionally to a maximum side of 1280 pixels. FFmpeg samples the first video stream at least one second apart on the source timeline. Each selected frame carries its presentation timestamp, rational time base and sample ordinal. Selection covers these samples only. Long clips should be processed with enough private temporary space for the sampled PNG files.

## Review the split

- `inventory.json` records relative source names, hashes, exact duplicates, decode failures, metadata, observations and grouping links. Keep it private.
- `summary.json` gives exclusion counts, the coarse yaw coverage and a split digest.
- `fit/`, `development/` and `evaluation/` each have their own `views.json` index. For nonempty splits the numbered `contact.jpg` follows the index order and shows yaw and score. Every selected PNG is paired with an array of 468 pixel coordinates in the resized image. The original source digest and video timing allow the view to be located again.
- Compare the fit sheet with the intended subject and period. A face detector cannot establish identity. Keep evaluation images separate from tuning and geometry estimation. Folder separation alone does not enforce OS access controls.

The initial ranking combines face size, Laplacian variance, contrast, exposure clipping, blink and expression scores, and the fraction of detected points inside the image. Scores are heuristic. The visibility term cannot detect all physical occlusions. Views with no face, multiple faces, very small faces or severe quality problems are excluded with reasons.

## Grouping rules

Each source is indivisible. Exact copies share a file digest. Connect stills where recorded local timestamps differ by at most 30 minutes. Connect sources with similar 256-bit horizontal difference hashes within 12 bits, ignoring nearly constant hashes. Merge transitive links across images and clips. These are provisional session groups. Missing timestamps, edited images and similar backgrounds can cause split or merged sessions.

Keep the highest ranked distinct view per 15-degree yaw bin, up to five per group. Reserve whole groups for evaluation and development in that order while retaining at least two fit groups and preserving available coarse left, center and right coverage. Without enough groups the corresponding split stays empty. An empty fit selection yields `insufficient_coverage`. All other results require review before fitting.

## Reproducibility

```powershell
.venv/Scripts/python.exe -I tests/check_scan.py --input $originals $newScan
```

Pass another scan directory as a second positional argument to compare two scans. The audit checks source coverage, hashes, view membership, capture boundaries, timestamps, landmark counts, duplicate pixels across roles and repeatability of selected content. It prints only counts. Repeated use of the same original collection can demonstrate repeatability. Independent generalization requires a separate study.
