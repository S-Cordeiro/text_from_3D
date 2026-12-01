"""Contact sheet of generated scenes: the views of each scene and, per object,
its size, its height above the ground and its visibility in each view.

Usage: python scripts/scene_contact_sheet.py DATASET [DATASET ...] [--out DIR]
Writes one PNG per scene (DIR/<dataset name>_<split>_<scene>.png, DIR defaults
to each dataset's folder) and prints the visibility table.

Visibility needs schema_version 2 (a `visibility` section in the config).
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CLEAR_PIXELS = 300       # same defaults as occlusion.clear_visible_pixels
REFERENCE_HIDDEN = 250   # and occlusion.reference_max_visible_pixels


def font(size):
    for name in ("DejaVuSans.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def object_rows(truth):
    """One row per object: label, size, lift above the ground, visible pixels per view."""
    rows = []
    for i, obj in enumerate(truth["objects"]):
        world = obj["object_to_world"]
        label = f"{obj.get('color_name', '')} {obj['type']}".strip()
        size = max(obj["dimensions"])
        # The center height minus half the vertical extent is only exact for an
        # upright object; enough to tell resting from floating.
        center_z = world[2][3]
        pixels = [view["visibility"][i]["visible_pixels"] for view in truth["cameras"]]
        rows.append((label, size, center_z, pixels))
    return rows


def describe(truth):
    lines = [f"{'objet':<18}{'taille':>7}{'z centre':>9}  " + " ".join(f"v{k:<5}" for k in range(len(truth['cameras'])))
             + " vues nettes"]
    hidden = 0
    for label, size, center_z, pixels in object_rows(truth):
        clear = sum(p >= CLEAR_PIXELS for p in pixels)
        mark = ""
        if pixels[0] <= REFERENCE_HIDDEN:
            mark = "  <- caché/absent en vue 0"
            hidden += sum(p >= CLEAR_PIXELS for p in pixels[1:]) >= 2
        lines.append(f"{label:<18}{size:>7.2f}{center_z:>9.2f}  "
                     + " ".join(f"{p:<6}" for p in pixels) + f" {clear:>3}{mark}")
    lines.append(f"objets cachés en vue 0 et nets dans >= 2 autres vues : {hidden}")
    return lines


def sheet(scene_dir, title):
    truth = json.loads((scene_dir / "ground_truth.json").read_text())
    images = [Image.open(scene_dir / view["image"]).convert("RGB") for view in truth["cameras"]]
    w, h = images[0].size
    columns = 4
    rows = (len(images) + columns - 1) // columns
    text = [title] + describe(truth)
    line_height = 16
    header = line_height * (len(text) + 1)
    canvas = Image.new("RGB", (columns * w, header + rows * (h + 18)), "white")
    draw = ImageDraw.Draw(canvas)
    mono = font(12)
    for k, line in enumerate(text):
        draw.text((6, 4 + k * line_height), line, fill="black", font=mono)
    for k, image in enumerate(images):
        x, y = (k % columns) * w, header + (k // columns) * (h + 18)
        canvas.paste(image, (x, y + 18))
        visible = sum(r["visible_pixels"] >= CLEAR_PIXELS for r in truth["cameras"][k]["visibility"])
        name = "vue 0 (référence)" if k == 0 else f"vue {k}"
        draw.text((x + 4, y + 2), f"{name} : {visible}/{len(truth['objects'])} objets nets",
                  fill="black", font=font(12))
    return canvas, text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for dataset in args.datasets:
        out = args.out or dataset
        out.mkdir(parents=True, exist_ok=True)
        for scene_dir in sorted(dataset.glob("*/scene_*")):
            title = f"{dataset.name} / {scene_dir.parent.name} / {scene_dir.name}"
            canvas, text = sheet(scene_dir, title)
            path = out / f"{dataset.name}_{scene_dir.parent.name}_{scene_dir.name}.png"
            canvas.save(path)
            print("\n".join(text), f"\n-> {path}\n")


if __name__ == "__main__":
    main()
