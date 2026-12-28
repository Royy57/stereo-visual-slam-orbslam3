#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw the README animation from a recorded KITTI 05 run.

  .venv/bin/python scripts/make_animation.py

Needs the KITTI 05 images, a run of nav.launch.py (runs/nav/05_gif) and a recording of
/map and /slam/path made during that run (runs/nav/05_gif_bag). Start the recording first:

  ros2 bag record -o runs/nav/05_gif_bag /map /slam/path
  ros2 launch stereo_slam_ros nav.launch.py sequence:=datasets/kitti/sequences/05 output:=runs/nav/05_gif

Every map shown is one
that the mapper published. The close-up of the loop closure is set for that run.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from make_figures import AQUA, BLUE, INK, KITTI_TIME_OFFSET, MUTED, ORANGE

FPS = 10
SIZE = (960, 540)
S = 2  # drawn at twice the size, then reduced, for smooth lines and text
CAMERA = (20, 214, 480)              # left, top, width
PANEL = (520, 20, 420, 500)          # map: left, top, width, height
WALL = (27.0, -1.0, 62.0)            # close-up of the doubled wall: centre x, y, width (m)
CLOSURE = (251.0, 252.7, 254.5)      # drive time: close-up starts, last look before, after
FREE, UNKNOWN = (255, 255, 255), (220, 220, 220)

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
data = {}  # filled before the workers start, shared with them


def font(size, bold=False):
    return ImageFont.truetype(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size * S)


def read_bag(folder):
    maps, paths = [], []
    with AnyReader([folder], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        wanted = [c for c in reader.connections if c.topic in ("/map", "/slam/path")]
        for connection, _, raw in reader.messages(connections=wanted):
            m = reader.deserialize(raw, connection.msgtype)
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 - KITTI_TIME_OFFSET
            if connection.topic == "/map":
                cells = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
                origin = m.info.origin.position
                maps.append((stamp, cells, m.info.resolution, (origin.x, origin.y)))
            else:
                paths.append((stamp, np.array([(p.pose.position.x, p.pose.position.y)
                                               for p in m.poses]).reshape(-1, 2)))
    return maps, paths


def latest(items, time):
    """The last message of the drive up to this time."""
    return max(np.searchsorted([i[0] for i in items], time, side="right") - 1, 0)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blend(a, b, x):
    """Between two views, with an even zoom."""
    width = a[2] ** (1 - x) * b[2] ** x
    k = x if abs(a[2] - b[2]) < 1e-6 else (a[2] - width) / (a[2] - b[2])
    return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, width)


def fit(points, margin=28, smallest=70):
    low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
    width = max(high[0] - low[0], (high[1] - low[1]) * PANEL[2] / PANEL[3], smallest)
    return (*(low + high) / 2, width)


def storyboard(maps, paths, end):
    """One dictionary per frame."""
    frames = []
    start, before, after = CLOSURE
    count = 9 * FPS
    times = np.linspace(0, start, count)
    views = np.array([fit(paths[latest(paths, t)][1]) for t in times])
    for i in range(1, count):  # follow the growing map without jerks
        views[i] = 0.6 * views[i - 1] + 0.4 * views[i]
    speed = f"{start / (count / FPS):.0f}x speed"
    for t, view in zip(times, views):
        frames.append(dict(time=t, view=tuple(view), speed=speed,
                           caption="Stereo camera in,\nmap out"))
    overview = tuple(views[-1])
    for i in range(12):
        frames.append(dict(time=start + (before - start) * i / 11, speed="slowed down",
                           view=blend(overview, WALL, ease((i + 1) / 12)),
                           caption="A street driven twice:\ndrift doubles the wall"))
    frames += [dict(frames[-1], mark="the same wall twice")] * 11
    frames += [dict(time=after, view=WALL, speed="slowed down", mark="one wall",
                    caption="Place recognized: ORB-SLAM3\ncorrects the drift")] * 17
    final = fit(np.vstack([paths[-1][1]]))
    speed = f"{(end - after) / 1.2:.0f}x speed"
    for i in range(12):
        frames.append(dict(time=after + (end - after) * (i + 1) / 12, speed=speed,
                           view=blend(WALL, final, ease((i + 1) / 12)),
                           caption="The map is rebuilt\nfrom the corrected poses"))
    for i in range(42):
        frames.append(dict(time=end, view=final, speed="after the drive", drawn=ease((i + 1) / 22),
                           caption="Nav2 plans paths\non the finished map"))
    return frames


def draw_map(view, grid):
    _, cells, resolution, origin = grid
    w, h = PANEL[2] * S, PANEL[3] * S
    pixel = view[2] / w
    x = view[0] + (np.arange(w) + 0.5 - w / 2) * pixel
    y = view[1] - (np.arange(h) + 0.5 - h / 2) * pixel
    col = np.floor((x - origin[0]) / resolution).astype(int)
    row = np.floor((y - origin[1]) / resolution).astype(int)
    c, r = (col >= 0) & (col < cells.shape[1]), (row >= 0) & (row < cells.shape[0])
    # Walls are one or two cells thick: widen them so that they survive the reduction
    size = 2 * int(np.ceil(1.3 * pixel * S / resolution / 2)) - 1
    walls = Image.fromarray((cells == 100).astype(np.uint8))
    walls = np.asarray(walls.filter(ImageFilter.MaxFilter(size)) if size > 1 else walls)
    out = np.full((h, w, 3), UNKNOWN, np.uint8)
    at = np.ix_(r, c)
    pick = np.ix_(row[r], col[c])
    part = out[at]
    part[cells[pick] == 0] = FREE
    part[walls[pick] == 1] = tuple(bytes.fromhex(INK[1:]))
    out[at] = part
    return Image.fromarray(out)


def render(frame):
    canvas = Image.new("RGB", (SIZE[0] * S, SIZE[1] * S), "white")
    draw = ImageDraw.Draw(canvas)
    left, top, width = (v * S for v in CAMERA)
    number = int(np.abs(data["times"] - frame["time"]).argmin())
    image = Image.open(data["images"] / f"{number:06d}.png").convert("RGB")
    image = image.resize((width, round(width * image.height / image.width)), Image.LANCZOS)
    canvas.paste(image, (left, top))
    draw.multiline_text((left, 108 * S), frame["caption"], font=font(26, True), fill=INK, spacing=8 * S)
    y = top + image.height + 14 * S
    draw.text((left, y), f"KITTI 05, {frame['time'] / 60:.0f}".rsplit(",")[0], font=font(17, True), fill=INK)
    clock = f"{int(frame['time']) // 60}:{int(frame['time']) % 60:02d}"
    draw.text((left + width, y), f"{clock} min   {frame['speed']}", font=font(17), fill=MUTED, anchor="ra")
    y += 34 * S
    draw.rectangle((left, y, left + width, y + 5 * S), fill=UNKNOWN)
    draw.rectangle((left, y, left + round(width * frame["time"] / data["end"]), y + 5 * S), fill=MUTED)
    draw.text((left, 486 * S), "ORB-SLAM3 poses, stereo depth, ROS 2 Nav2", font=font(15), fill=MUTED)

    # A map is shown with the path it was built from
    grid = data["maps"][latest(data["maps"], frame["time"])]
    path = data["paths"][latest(data["paths"], frame["time"])][1]
    view = frame["view"]
    panel = draw_map(view, grid)
    pen = ImageDraw.Draw(panel)
    scale = panel.width / view[2]

    def to_pixel(points):
        points = np.atleast_2d(points)
        return [((x - view[0]) * scale + panel.width / 2, panel.height / 2 - (y - view[1]) * scale)
                for x, y in points]

    def dot(point, radius, color, square=False):
        (x, y), = to_pixel(point)
        shape = pen.rectangle if square else pen.ellipse
        for r, fill in ((radius + 2, "white"), (radius, color)):
            shape((x - r * S, y - r * S, x + r * S, y + r * S), fill=fill)

    if len(path) > 1:
        pen.line(to_pixel(path), fill=MUTED, width=round(1.5 * S), joint="curve")
    if "drawn" in frame:
        for (line, goal), color, thick in zip(data["plans"][::-1], (AQUA, ORANGE, BLUE), (6.5, 4, 1.8)):
            n = max(2, round(len(line) * frame["drawn"]))
            pen.line(to_pixel(line[:n]), fill=color, width=round(thick * S), joint="curve")
            if frame["drawn"] >= 1:
                dot(goal, 6, color)
    if len(path):
        dot(path[-1], 5, INK, square=True)
    if "mark" in frame:
        x, y = panel.width / 2, panel.height * 0.72
        pen.line([(x, y), to_pixel((22, -4.8 if "twice" in frame["mark"] else -3.6))[0]], fill=ORANGE, width=3 * S)
        box = pen.textbbox((x, y), frame["mark"], font=font(18, True), anchor="mm")
        pen.rectangle((box[0] - 10 * S, box[1] - 8 * S, box[2] + 10 * S, box[3] + 8 * S), fill="white",
                      outline=ORANGE, width=2 * S)
        pen.text((x, y), frame["mark"], font=font(18, True), fill=INK, anchor="mm")
    canvas.paste(panel, (PANEL[0] * S, PANEL[1] * S))
    draw.rectangle((PANEL[0] * S, PANEL[1] * S, (PANEL[0] + PANEL[2]) * S, (PANEL[1] + PANEL[3]) * S),
                   outline="#c8c8c8", width=S)
    return canvas.resize(SIZE, Image.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=Path("runs/nav/05_gif"))
    parser.add_argument("--bag", type=Path, default=Path("runs/nav/05_gif_bag"))
    parser.add_argument("--sequence", type=Path, default=Path("datasets/kitti/sequences/05"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures/demo_kitti05.gif"))
    parser.add_argument("--greys", type=int, default=22, help="fewer make a smaller file")
    args = parser.parse_args()
    for path in (args.run / "plans/summary.json", args.bag, args.sequence / "times.txt"):
        if not path.exists():
            raise SystemExit(f"error: missing input: {path}")

    summary = json.loads((args.run / "plans/summary.json").read_text())
    plans = [(np.loadtxt(args.run / f"plans/path_{i}.csv", delimiter=",", skiprows=1), plan["goal"])
             for i, plan in enumerate(summary["plans"], 1)]
    maps, paths = read_bag(args.bag)
    times = np.loadtxt(args.sequence / "times.txt")
    data.update(plans=plans, times=times, end=times[-1], images=args.sequence / "image_0", paths=paths)
    frames = storyboard(maps, paths, times[-1])
    # Keep only the maps that are shown
    data["maps"] = [maps[i] for i in sorted({latest(maps, f["time"]) for f in frames})]
    del maps
    with multiprocessing.get_context("fork").Pool(4) as pool:
        images = pool.map(render, frames, chunksize=4)

    # One fixed palette: greys for camera and map, and each path colour with its soft edges
    shades = [(v, v, v) for v in np.linspace(0, 255, args.greys).round().astype(int)] + [UNKNOWN]
    for color in (AQUA, ORANGE, BLUE):
        rgb = np.array(list(bytes.fromhex(color[1:])))
        shades += [tuple((rgb * k + 255 * (1 - k)).astype(int)) for k in (1, 0.66, 0.33)]
    palette = Image.new("P", (1, 1))
    palette.putpalette([int(v) for shade in shades for v in shade])
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=1000 // FPS,
                   loop=0, optimize=False)
    print(f"{args.output}: {len(images)} frames, {len(images) / FPS:.1f} s, "
          f"{args.output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
