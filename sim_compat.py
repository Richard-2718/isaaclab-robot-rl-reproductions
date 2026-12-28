"""Compatibility for Isaac Lab 3.0 scene discovery on Isaac Sim 6.0."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def separate_cabinet_views():
    """Read root-link aliases from homogeneous PhysX views during scene setup.

    In Sim 6.0, requesting link_paths from one mixed Panda + cabinet view
    can crash the native tensors plugin. Only the alias discovery pass needs
    this workaround. Each task articulation still uses a real PhysX view.
    """
    from omni.physics.tensors.api import SimulationView

    original = SimulationView.create_articulation_view

    def grouped(view, pattern):
        if isinstance(pattern, list) and all(isinstance(p, str) for p in pattern):
            groups = {}
            for path in pattern:
                groups.setdefault(path.split("/")[-1], []).append(path)
            if set(groups) == {"Robot", "Cabinet"}:
                links = {}
                for paths in groups.values():
                    part = original(view, paths)
                    links.update(zip(part.prim_paths, part.link_paths, strict=True))
                if set(links) != set(pattern):
                    raise RuntimeError("PhysX root aliases do not match scene articulation paths")
                return SimpleNamespace(prim_paths=pattern, link_paths=[links[p] for p in pattern])
        return original(view, pattern)

    with patch.object(SimulationView, "create_articulation_view", grouped):
        yield
