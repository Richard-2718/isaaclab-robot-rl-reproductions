"""Reconstruct recorded Isaac Lab motion with CPU Cycles.

Walkers share one orthographic view and one spatial origin. Floor graduations
are 10 cm apart along world X, with a longer tick every 50 cm and 1 m. Franka
appears in separate panels, with a fixed camera or a handle-relative close-up.
Colours, lights and the ruler are illustrative. Every pose is an original
sample, without interpolation. Choose separated instants for moving robots
to avoid overlapping exposures. A common --span keeps two strips to scale.

Use the separate rendering environment described in render_poses.py.
"""

import argparse
from datetime import datetime, timezone
from email.utils import format_datetime
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile

from render_poses import add_part, material, PALETTE, read_frame, read_shapes, setup_scene


def sample_frames(path, times):
    """Select distinct samples and reject times that alias after snapping."""
    frames = [read_frame(path, t) for t in times]
    if len(frames) < 2 or any(a[1] >= b[1] for a, b in zip(frames, frames[1:])):
        raise ValueError("Select at least two distinct recorded times in ascending order")
    task = frames[0][0]
    if task not in ("humanoid", "ant", "franka") or any(f[0] != task for f in frames):
        raise ValueError("Expected a single Isaac Lab task")
    return task, frames


def graduations(lo, hi):
    """World X, length and width of each floor tick, in metres."""
    for i in range(math.ceil(10 * lo), math.floor(10 * hi) + 1):
        length, width = {0: (.26, .023), 5: (.17, .016)}.get(i % 10, (.087, .012))
        yield i / 10, length, width


def ruler(x0, x1, y, origin_x):
    import bpy

    vertices, faces = [], []
    for x, length, width in graduations(x0 + origin_x, x1 + origin_x):
        a, b = x - origin_x - width / 2, x - origin_x + width / 2
        offset = len(vertices)
        vertices.extend([(a, y, .0001), (b, y, .0001), (b, y + length, .0001), (a, y + length, .0001)])
        faces.append(tuple(range(offset, offset + 4)))
    mesh = bpy.data.meshes.new("Metric scale")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    PALETTE["Inlay"] = ("455d7a", .04, .46)
    mesh.materials.append(material("Inlay"))
    bpy.context.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))


def build_geometry(task, shapes, frames, origin):
    """Build each local visual once and instance it using measured rigid transforms."""
    import bpy
    from mathutils import Quaternion
    import numpy as np

    collection = bpy.context.collection
    bounds = []
    instances = [[] for _ in frames]
    for part in shapes:
        before = set(collection.objects)
        vertices = add_part(task, part, np.array([0., 0., 0., 0., 0., 0., 1.]), np.zeros(3))
        template, = set(collection.objects) - before
        for i, (_, _, _, poses) in enumerate(frames):
            pose = poses[part["owner"], part["body"]]
            rotation = Quaternion((pose[6], *pose[3:6])).normalized()
            obj = template
            if i:
                obj = bpy.data.objects.new(template.name, template.data)
                collection.objects.link(obj)
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = rotation
            obj.location = pose[:3] - origin
            xyz = vertices @ np.asarray(rotation.to_matrix()).T + pose[:3] - origin
            bounds.extend(product(*zip(xyz.min(0), xyz.max(0))))
            instances[i].append(obj)
    return np.asarray(bounds), instances


def studio(scene, task, target, view, width):
    import bpy
    from mathutils import Vector

    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = width * max(1., scene.render.resolution_y / scene.render.resolution_x)
    camera.location = Vector(target) + Vector(view).normalized() * max(8., 2 * width)
    camera.data.clip_end = max(500., 8 * width)
    camera.rotation_euler = (-Vector(view)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    # Broad sun for a uniform floor. Long strip lights shape specular reflections.
    for offset, energy, angle, rgb in [
        ((-1.2, -3.6, 7.), 2.32, .36, (1., .96, .91)),
        ((1.2, 4.6, 6.), 1.36, .64, (.86, .94, 1.)),
        ((1.8, -.4, .7), .36, .82, (.80, .91, 1.)),
    ]:
        bpy.ops.object.light_add(type="SUN")
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.color = rgb
        lamp.data.angle = angle
        lamp.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
    for offset, energy, size_y in [((0, -4., 2.), 2.0, .5), ((0, 1.6, 3.), 2.5, .32)]:
        bpy.ops.object.light_add(type="AREA", location=Vector(target) + Vector(offset))
        strip = bpy.context.object
        strip.data.shape = "RECTANGLE"
        strip.data.size = max(6, 2 * width)
        strip.data.size_y = size_y
        strip.data.energy = energy * strip.data.size
        strip.data.diffuse_factor = .15
        strip.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()

    if task != "franka":
        for name in ("gold", "sky", "blue", "navy"):
            inputs = material(name).node_tree.nodes["Principled BSDF"].inputs
            inputs["Metallic"].default_value = .62 if name == "gold" else .37
            inputs["Roughness"].default_value = .24 if name == "gold" else .29
            inputs["Coat Weight"].default_value = .24
            inputs["Coat Roughness"].default_value = .20


def track_view(points, elevation, azimuth):
    """Project the full sequence and floor ruler into one orthographic image."""
    import numpy as np

    a, b = math.radians(elevation), math.radians(azimuth)
    lo = points.min(0)
    hi = points.max(0)
    ruler_y = lo[1] - .38
    endpoints = list(product([lo[0], hi[0]], [ruler_y, ruler_y + .26], [0.]))
    corners = np.vstack((points, endpoints))
    view = np.array([math.sin(b) * math.cos(a), -math.cos(b) * math.cos(a), math.sin(a)])
    right = np.array([math.cos(b), math.sin(b), 0.])
    axes = np.array([right, np.cross(view, right), view])
    projected = corners @ axes.T
    low, high = projected.min(0), projected.max(0)
    height = (high[1] - low[1]) * 1.16
    width = high[0] - low[0] + .22 * height
    target = ((high + low) / 2) @ axes
    return target, view, width, height, (lo[0], hi[0], ruler_y)


def handle_target(poses):
    """Center a small field of view on the measured top handle in the Direct task."""
    from drawer_geometry import rotation

    handle = poses["cabinet", "drawer_handle_top"]
    return handle[:3] + rotation(handle[3:]) @ [.305, 0., .01]


def render(args, task, frames, source):
    from PIL import Image, PngImagePlugin

    shapes = read_shapes(args.assets, task)
    import bpy
    import numpy as np

    panels = len(frames) if task == "franka" else 1
    origin = np.zeros(3)
    if task != "franka":
        origin[:2] = np.mean([frame[3]["robot", "torso"][:2] for frame in frames], axis=0)

    scene = setup_scene(argparse.Namespace(width=args.width, height=args.width, samples=args.samples))
    scene.render.threads = 5
    floor = bpy.context.object
    if task == "franka":
        PALETTE.update(
            CabinetBody=("718ba8", .09, .36), CabinetFront=("a2cdde", .14, .32),
            CabinetHardware=("284b63", .62, .24),
        )
    bounds, groups = build_geometry(task, shapes, frames, origin)
    if task != "franka":
        elevation = args.elevation or (14 if task == "humanoid" else 38)
        target, view, width, height, scale = track_view(bounds, elevation, args.azimuth)
        if args.span is not None:
            if args.span < width:
                raise ValueError(f"Choose a span of at least {math.ceil(width * 100) / 100:.2f} m")
            width = args.span
        ruler(*scale, origin[0])
    elif args.handle:
        target, view, width, height = handle_target(frames[0][3]), (-.28, -1., .22), .28, .20
    elif args.close:
        target, view, width, height = (.22, 0., .73), (-.86, -1., .25), .75, .56
    else:
        target, view, width, height = (.40, 0., .43), (-.54, -1., .40), 1.82, 1.31
    # The floor extends beyond shallow camera rays, even for long sequences.
    floor.scale = (max(1., width), max(1., width), 1.)
    gap = round(.05 * args.width / panels)
    nx = (args.width - (panels - 1) * gap) // panels
    ny = round(nx * height / width)
    scene.render.resolution_x = nx
    scene.render.resolution_y = ny
    studio(scene, task, target, view, width)
    sheet = Image.new("RGB", (panels * nx + (panels - 1) * gap, ny), "white")
    info = PngImagePlugin.PngInfo()
    trace = json.loads(source)
    evidence = {
        "task": task, "frames": [f[1] for f in frames], "seconds": [f[2] for f in frames],
        "env_id": trace["episode"]["env_id"], "sample_period": trace["sample_period"],
        "replay_sha256": hashlib.sha256(source).hexdigest(),
        "projection": "orthographic", "targets_world_m": [], "samples": args.samples,
        "panels": panels, "panel_width_m": float(width), "camera_direction_from_target": list(view),
        "ruler_spacing_m": .1 if task != "franka" else None, "close": args.close, "handle": args.handle,
    }
    detail = "top handle" if args.handle else "gripper" if args.close else "motion sequence"
    title = f"Isaac Lab {task.title()} {detail}"
    info.add_text("Title", title)
    if args.author:
        info.add_text("Author", args.author)
    info.add_text("Last Modified By", "Q")
    info.add_text("Software", "Blender " + bpy.app.version_string + " Cycles CPU")
    with tempfile.TemporaryDirectory() as folder:
        for i in range(panels):
            if args.handle:
                from mathutils import Vector
                current = handle_target(frames[i][3])
                scene.camera.location += Vector(current - target)
                target = current
            evidence["targets_world_m"].append(list(origin + target))
            if panels > 1:
                for j, objects in enumerate(groups):
                    for obj in objects:
                        obj.hide_render = i != j
            scene.render.filepath = str(Path(folder) / f"panel_{i}.png")
            bpy.ops.render.render(write_still=True)
            with Image.open(scene.render.filepath) as image:
                sheet.paste(image, ((nx + gap) * i, 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    info.add_text("Description", json.dumps(evidence, allow_nan=False))
    info.add_text("Creation Time", format_datetime(datetime.now(timezone.utc), usegmt=True))
    with args.output.open("xb") as destination:
        sheet.save(destination, format="PNG", pnginfo=info)
    print(f"{title} | {evidence['seconds']} s | {sheet.size} -> {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--times", type=float, nargs="+", required=True, help="Seconds, snapped to recorded frames")
    p.add_argument("--author")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--width", type=int, default=2400, help="Total pixel width, rounded down to whole panels")
    p.add_argument("--samples", type=int, default=24)
    detail = p.add_mutually_exclusive_group()
    detail.add_argument("--close", action="store_true", help="Frame the Franka gripper and top drawer")
    detail.add_argument("--handle", action="store_true", help="Track the top handle at a fixed scale")
    p.add_argument("--elevation", type=float, help="Walker camera angle in degrees above horizontal")
    p.add_argument("--azimuth", type=float, default=0, help="Walker camera yaw in degrees from the side")
    p.add_argument("--span", type=float, help="Shared image width in metres for walker comparisons")
    args = p.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        p.error("Choose a new PNG output")
    if args.samples < 1 or args.width < 64 * len(args.times):
        p.error("Use a positive sample count and at least 64 pixels per pose")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "5"
    source = args.trajectory.read_bytes()
    try:
        task, frames = sample_frames(args.trajectory, args.times)
    except ValueError as error:
        p.error(str(error))
    if args.trajectory.read_bytes() != source:
        p.error("Recording changed while loading frames")
    if (args.close or args.handle) and task != "franka":
        p.error("--close and --handle require a Franka trajectory")
    if args.elevation is not None and (task == "franka" or not 5 <= args.elevation <= 80):
        p.error("--elevation requires a walker and an angle from 5 to 80 degrees")
    if args.azimuth and (task == "franka" or not -70 <= args.azimuth <= 70):
        p.error("--azimuth requires a walker and an angle from -70 to 70 degrees")
    if args.span is not None and (task == "franka" or not math.isfinite(args.span) or args.span <= 0):
        p.error("--span requires a walker and a positive, finite image width")
    render(args, task, frames, source)


if __name__ == "__main__":
    main()
