"""Render a measured Isaac Lab pose using local USD visuals and CPU Cycles.

Use a separate CPython 3.11 environment with bpy==4.5.3, usd-core==25.11,
numpy==1.26.4 and Pillow. No Isaac Sim installation is needed for rendering.
The colours, lighting and camera are for illustration. Link locations, the
floor plane and all visual geometry are in metres. No pose interpolation.
"""

import argparse
from datetime import datetime, timezone
from email.utils import format_datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def read_frame(path, seconds):
    import numpy as np

    trace = json.loads(path.read_text(encoding="utf-8"))
    period = float(trace["sample_period"])
    links = [tuple(pair) for pair in trace["links"]]
    frames = trace["poses"]
    if not math.isfinite(period) or period <= 0 or not frames or len(set(links)) != len(links):
        raise ValueError("Invalid sample period, empty trajectory or duplicate link")
    if seconds is None:
        index = len(frames) // 2
    else:
        if not 0 <= seconds <= (len(frames) - 1) * period + 1e-8:
            raise ValueError(f"Time must be within [0, {(len(frames)-1)*period:.9g}] s")
        index = math.floor(seconds / period + 0.5)
    frame = np.asarray(frames[index], dtype=float)
    if frame.shape != (len(links), 7) or not np.isfinite(frame).all():
        raise ValueError("Expected one finite XYZ, XYZW pose per link")
    if not np.allclose(np.linalg.norm(frame[:, 3:], axis=1), 1, atol=1e-4):
        raise ValueError("Expected unit quaternions")
    return trace["task"], index, index * period, dict(zip(links, frame))


def read_shapes(root, task):
    # Blender and the standalone OpenUSD wheels can load incompatible DLLs.
    # Keep OpenUSD in a separate process and pass only geometry over stdout.
    exporter = (
        "import sys, json; from pathlib import Path; from pxr import Work; "
        "Work.SetConcurrencyLimit(3); from geometry import extract; "
        "print(json.dumps(extract(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))"
    )
    return json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", exporter, str(root.resolve()), task],
        cwd=Path(__file__).resolve().parent,
    ))


# Base colour (sRGB), metallic fraction and roughness.
PALETTE = {
    "navy": ("173758", .26, .28), "blue": ("167ab5", .18, .25),
    "sky": ("57bee7", .13, .26), "gold": ("ffb526", .15, .28),
    "white": ("e1e7ed", .08, .27), "off_white": ("a9b5c1", .26, .31),
    "black": ("1b2430", .24, .33), "light_blue": ("37afe6", .15, .27),
    "green": ("31abca", .16, .24),
    "CabinetBody": ("91b6cf", .02, .36), "CabinetFront": ("b6d6eb", .03, .32),
    "CabinetHardware": ("49596c", .62, .24),
}


def material(name):
    import bpy
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    colour, metal, rough = PALETTE[name]
    rgb = [int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"].inputs
    bsdf["Base Color"].default_value = [
        v / 12.92 if v < .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb
    ] + [1]
    bsdf["Metallic"].default_value = metal
    bsdf["Roughness"].default_value = rough
    return mat


def paint(task, part):
    if part["material"]:
        return part["material"]
    body = part["body"]
    if task == "ant":
        if part["kind"] == "sphere":
            return "gold"
        return "sky" if body.endswith("_foot") else "blue"
    if body in {"head", "right_hand", "left_hand"}:
        return "gold"
    if body.endswith(("_foot", "_waist")) or body == "pelvis":
        return "navy"
    return "sky" if body.endswith(("_lower_arm", "_shin")) else "blue"


def round_shape(radius, height):
    """A sphere or a Y-axis capsule, using the USD centre-to-centre length."""
    import numpy as np
    segments = 96
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 49)[1:-1]
    angle = np.arange(segments) * (2 * np.pi / segments)
    rings = [(a, 0.) for a in latitude]
    if height:
        # Add paint boundaries on the straight section, leaving both caps
        # the same colour where adjacent Ant links share a spherical surface.
        rings = [(a, -.5) for a in latitude[:24]] + [(0., s) for s in (-.41, .41)] + [
            (a, .5) for a in latitude[23:]
        ]
    normals = [[0, -1, 0]]
    points = [[0, -radius - height / 2, 0]]
    faces = []
    ids = np.arange(segments) + 1
    next_ids = np.roll(ids, -1)
    faces.extend(zip(np.zeros(segments, int), ids, next_ids))
    for j, (a, offset) in enumerate(rings):
        n = np.column_stack((np.cos(a) * np.cos(angle), np.full(segments, np.sin(a)), np.cos(a) * np.sin(angle)))
        normals.extend(n)
        points.extend(radius * n + [0., height * offset, 0.])
        if j:
            faces.extend(zip(ids, ids + segments, next_ids + segments, next_ids))
            ids += segments
            next_ids += segments
    faces.extend(zip(ids, np.full(segments, len(points)), next_ids))
    points.append([0, radius + height / 2, 0])
    normals.append([0, 1, 0])
    return np.asarray(points), np.asarray(normals), faces


def add_part(task, part, pose, origin):
    import bpy
    from mathutils import Quaternion
    import numpy as np

    # Recorder stores xyzw, Blender's Quaternion constructor takes wxyz.
    q = Quaternion((pose[6], *pose[3:6])).normalized()
    world = np.eye(4)
    world[:3, :3] = np.asarray(q.to_matrix())
    world[:3, 3] = pose[:3] - origin
    # Convert USD row vectors to column vectors, then apply the link pose.
    transform = world @ np.asarray(part["matrix"]).reshape(4, 4).T
    if part["kind"] == "mesh":
        points = np.reshape(part["vertices"], (-1, 3))
        normals = np.reshape(part["normals"], (-1, 3))
        # Degenerate USD triangles can break custom split normal calculation.
        tri = np.reshape(part["indices"], (-1, 3))
        a, b, c = points[tri].transpose(1, 0, 2)
        faces = tri[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13].tolist()
    else:
        points, normals, faces = round_shape(part["radius"], part.get("height", 0.))
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    normals = normals @ np.linalg.inv(transform[:3, :3])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh = bpy.data.meshes.new(part["body"] + "." + part["name"])
    mesh.from_pydata(xyz.tolist(), [], faces, shade_flat=False)
    mesh.validate()
    mesh.update()
    mesh.normals_split_custom_set(normals[[loop.vertex_index for loop in mesh.loops]].tolist())
    mesh.materials.append(material(paint(task, part)))
    if task == "ant" and part["kind"] == "capsule":
        mesh.materials.append(material("navy"))
        y = points[:, 1]
        for poly in mesh.polygons:
            mean_y = sum(y[i] for i in poly.vertices) / len(poly.vertices)
            poly.material_index = int(abs(mean_y) > .41 * part["height"])
    bpy.context.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))
    return xyz

def setup_scene(args):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 3
    scene.cycles.samples = args.samples
    scene.cycles.seed = 11
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_use_gpu = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .26

    # A matte ground plane gives the contact patch an actual diffuse bounce.
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0., 0., 0.))
    floor = bpy.data.materials.new("White matte")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1., 1., 1., 1.)
    floor.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1.
    bpy.context.object.data.materials.append(floor)
    return scene


def studio(scene, task, poses, points, close):
    import bpy
    from mathutils import Vector
    import numpy as np

    view = {"ant": (1.25, -3.0, 3.2), "humanoid": (1.7, -3., .85), "franka": (-2.35, -3., 1.48)}[task]
    if close:
        view = (-1.45, -3., .98)
    rotation = Vector(tuple(-v for v in view)).to_track_quat("-Z", "Y")
    axes = np.array(rotation.to_matrix())
    aspect = scene.render.resolution_x / scene.render.resolution_y
    if close:
        target = (poses["robot", "panda_leftfinger"][:3] + poses["robot", "panda_rightfinger"][:3]) / 2
        width = max(.44, .30 * aspect)
    elif task == "franka":
        # Fixed framing across pilot and target trajectories.
        target, width = np.array([.44, 0., .42]), max(1.96, 1.46 * aspect)
    else:
        projected = points @ axes
        lo, hi = projected.min(0), projected.max(0)
        target = axes @ ((lo + hi) / 2)
        width = max(1.2 * (hi[0] - lo[0]), 1.24 * (hi[1] - lo[1]) * aspect)
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = width / min(1., aspect)
    camera.location = Vector(target) + Vector(view).normalized() * 6.
    camera.rotation_euler = rotation.to_euler()
    scene.camera = camera

    for offset, irradiance, angle, rgb in [
        ((-2., -2.2, 5.8), 2.14, .52, (1., .96, .90)),
        ((2.6, -1.3, 2.), .78, .62, (.8, .91, 1.)),
        ((.5, 2.2, 4.2), 1.59, .65, (.90, .95, 1.)),
    ]:
        bpy.ops.object.light_add(type="SUN", location=Vector(offset) + Vector(target))
        lamp = bpy.context.object
        lamp.data.energy = irradiance
        lamp.data.color = rgb
        lamp.data.angle = angle
        lamp.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--assets", type=Path, required=True, help="Local asset directory containing Isaac/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author", help="Optional PNG author credit")
    parser.add_argument("--time", type=float, help="Nearest recorded time in seconds (default: middle frame)")
    parser.add_argument("--width", type=int, default=1350)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--samples", type=int, default=16, help="Maximum CPU path samples per pixel")
    parser.add_argument("--close", action="store_true", help="Frame the Franka fingers and nearby handle")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or min(args.width, args.height, args.samples) < 1:
        parser.error("Choose a PNG output, positive dimensions and a positive sample count")
    if args.output.exists():
        parser.error(f"Refusing to overwrite an existing file: {args.output}")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "3"
    task, index, time, poses = read_frame(args.trajectory, args.time)
    if args.close and task != "franka":
        parser.error("--close requires a Franka trajectory")
    shapes = read_shapes(args.assets, task)

    import bpy
    import numpy as np
    from PIL import Image, PngImagePlugin

    scene = setup_scene(args)
    origin = np.zeros(3)
    if task != "franka":
        # Common horizontal translation avoids precision loss far down the track.
        origin[:2] = poses["robot", "torso"][:2]
    points = [add_part(task, part, poses[part["owner"], part["body"]], origin) for part in shapes]
    studio(scene, task, poses, np.vstack(points), args.close)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    title = f"Isaac Lab {task.title()} at {time:.3f} s"
    info = PngImagePlugin.PngInfo()
    info.add_text("Title", title)
    if args.author:
        info.add_text("Author", args.author)
    info.add_text("Last Modified By", "Q")
    info.add_text("Software", "Blender " + bpy.app.version_string + " Cycles CPU")
    details = {"task": task, "frame": index, "seconds": time, "close": args.close}
    info.add_text("Description", json.dumps(details, allow_nan=False))
    with tempfile.TemporaryDirectory() as folder:
        scene.render.filepath = str(Path(folder) / "pose.png")
        bpy.ops.render.render(write_still=True)
        info.add_text("Creation Time", format_datetime(datetime.now(timezone.utc), usegmt=True))
        with Image.open(scene.render.filepath) as image, args.output.open("xb") as destination:
            image.save(destination, format="PNG", pnginfo=info)
    print(f"{title}, recorded frame {index} -> {args.output}")


if __name__ == "__main__":
    main()
