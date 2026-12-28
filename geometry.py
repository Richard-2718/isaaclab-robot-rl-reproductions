"""Build local playback geometry from NVIDIA Isaac 6.2 assets.

USD files and their visual designs belong to their respective rights holders.
The repository contains only the reader. Keep extracted geometry local.
"""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


_MODELS = {
    "ant": "Isaac/Robots/IsaacSim/Ant/ant_instanceable.usd",
    "humanoid": "Isaac/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd",
    "franka": "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda",
    "cabinet": "Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd",
}
_CABINET_MATERIALS = {
    "material_White": "CabinetBody",
    "material_Front": "CabinetFront",
    "material_Grey": "CabinetHardware",
}


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def _mesh(prim):
    """Index coincident corners while keeping cabinet edges and Panda creases."""
    mesh = UsdGeom.Mesh(prim)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"Expected the triangulated Isaac 6.2 asset at {prim.GetPath()}")
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    xyz = np.asarray(mesh.GetPointsAttr().Get())[corners]
    normals = UsdGeom.PrimvarsAPI(prim).GetPrimvar("normals")
    if normals:
        # Panda has nearly one vertex per corner. Smooth nearby facet normals
        # at identical positions, preserving sharp boundaries and material seams.
        n = np.asarray(normals.ComputeFlattened(), dtype=float).copy()
        points, ids = np.unique(xyz, axis=0, return_inverse=True)
        ids = ids.ravel()
        summed = np.zeros_like(points, dtype=float)
        np.add.at(summed, ids, n)
        mean = _unit(summed)[ids]
        smooth = np.sum(n * mean, axis=1) > np.cos(np.deg2rad(25))
        n[smooth] = mean[smooth]
    else:
        # Cabinet normals are stored directly on each face corner.
        n = np.asarray(mesh.GetNormalsAttr().Get(), dtype=float).copy()
    if n.shape != xyz.shape:
        raise ValueError(f"Expected face-varying normals at {prim.GetPath()}")
    # Some cabinet corners have zero normals. Use the triangle's winding there.
    missing = np.linalg.norm(n, axis=1) < 1e-9
    if missing.any():
        a, b, c = xyz.astype(float).reshape(-1, 3, 3).transpose(1, 0, 2)
        faces = np.cross(b - a, c - a)
        faces[np.linalg.norm(faces, axis=1) < 1e-12] = (0, 0, 1)
        n[missing] = faces[np.flatnonzero(missing) // 3]
    data = np.column_stack((xyz.astype(float).round(7), _unit(n).round(5)))
    packed, index = np.unique(data, axis=0, return_inverse=True)
    bindings = prim.GetRelationship("material:binding").GetForwardedTargets()
    material = bindings[0].name if bindings else ""
    return {
        "kind": "mesh",
        "material": _CABINET_MATERIALS.get(material, material),
        "vertices": packed[:, :3].ravel().tolist(),
        "normals": packed[:, 3:].ravel().tolist(),
        "indices": index.ravel().tolist(),
    }


def _parts(path, owner):
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        shape = UsdGeom.Gprim(prim)
        if shape.ComputePurpose() not in ("default", "render") or shape.ComputeVisibility() == "invisible":
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body:
            raise ValueError(f"No rigid body for {prim.GetPath()}")
        local, reset = cache.ComputeRelativeTransform(prim, body)
        if reset:
            local = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
        part = {"owner": owner, "body": body.GetName(), "name": prim.GetName(), "material": ""}
        if prim.IsA(UsdGeom.Mesh):
            part.update(_mesh(prim))
        elif prim.IsA(UsdGeom.Capsule):
            capsule = UsdGeom.Capsule(prim)
            axis = "XYZ".index(capsule.GetAxisAttr().Get())
            # The local capsule mesh points along Y. USD specifies the axis.
            rotate = Gf.Rotation(Gf.Vec3d.YAxis(), Gf.Vec3d.Axis(axis))
            local = Gf.Matrix4d(1).SetRotate(rotate) * local
            part.update(kind="capsule", radius=capsule.GetRadiusAttr().Get(), height=capsule.GetHeightAttr().Get())
        elif prim.IsA(UsdGeom.Sphere):
            part.update(kind="sphere", radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        else:
            raise ValueError(f"Unexpected visual shape at {prim.GetPath()}")
        # Preserve the USD row order. The Blender renderer transposes at load.
        part["matrix"] = np.asarray(local).ravel().tolist()
        yield part


def extract(asset_root: Path, task: str) -> list[dict]:
    """Read visible shapes in rigid-body frames, in metres, with USD matrices.

    Mesh arrays are flat XYZ positions, XYZ normals and triangle indices.
    A capsule's height is the distance between its two hemisphere centres.
    """
    if task not in ("ant", "humanoid", "franka"):
        raise ValueError(f"Unknown task: {task}")
    result = list(_parts(asset_root / _MODELS[task], "robot"))
    if task == "franka":
        result.extend(_parts(asset_root / _MODELS["cabinet"], "cabinet"))
    return result
