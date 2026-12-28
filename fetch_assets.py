"""Fetch and verify the 28 NVIDIA Isaac 6.2 assets used by these tasks."""

import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
SHA256 = {
    "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/Materials/Textures/default_ground_plane_albedo.png": "77e892ff1af1b2495b85d62b4db2666fc3f890db0810a528b4f5deb789cc8d33",
    "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/Materials/Textures/default_ground_plane_roughness.png": "05174665e989af098f6e0a3d38ebfe09d3e8ce71a7bc2c3e65bbebe74b113a27",
    "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda": "8d86d2473acd68f6e4f3763c52347eee283b521303c56d29b8bd733c72811636",
    "Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda": "eaf27723ba1934d792c6876679eb75491bdff944ad108d4e59734fa07dc65809",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/Physics/mujoco.usda": "82f363dd872bd8ca88847a76b1daf267fdace4095f6d505f3eb16acf49596f8d",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/Physics/physics.usda": "0dc38454f02ea14d9ddd2437995fdc7c4a65634443cacdcc2a04e3de25655e00",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/Physics/physx.usda": "cf5d9c127149518114dcdb84fac18ff89bb4700bb9aabe9e803114e85372f070",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/base.usda": "17091b4d8e3136901541d497c0c8fe671a3192f5f4763e709193d477fc9618d0",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/base_flat_hulls.usda": "9cfd0feccf60022c9c1fd08c5d2e25035f4196f7ade03c2cecd0fc4bea21f4a2",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/base_flat_primitives.usda": "12d94dbad7b60dfa794d9717f9f82f311911f2b4ba0334ee89bb49168d4ca4e7",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/geometries.usd": "c64f015a69302f5b277040fc54fc7addedab49c47e67d1b79f374414dd4e991b",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/instances.usda": "d151d980980479a03818fe6be4ba983a99b9a5482caa6de233d11fd5bd247726",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/instances_physx_hulls_clean.usda": "50254bc251e240439ae5bcce491c8d84ef5eae6da21d6ff5115b113b368b0a4d",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/materials.usda": "3b87896947047adc23abafac72ccb113b26a32293645db8e755c51f2abe58b9b",
    "Isaac/IsaacLab/Robots/FrankaEmika/payloads/robot.usda": "060bd8bc6f47b6d57ef918d05629af36763998a275c5102bd4aa4540e0fcf15b",
    "Isaac/Props/Sektion_Cabinet/configurations/cabinet_default_physics.usd": "7a1d635e288b0d00b2e5887cdb3098b137338ef486fac3f2f9af57a5f0e7580a",
    "Isaac/Props/Sektion_Cabinet/configurations/cabinet_lab.usd": "ca009e6543436e23dc48f64e7da7d6ddcd46638207dfdcfbdc65c3a16bfc9894",
    "Isaac/Props/Sektion_Cabinet/sektion_cabinet_collisions.usd": "8f24378d0af7b5a8e056b26a65f1a48fe37db93b3d6be601680bb4f51e0feba6",
    "Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd": "2127428f2b245451e6d7d7f47b225ed591666f7db19a783ba0a26abb9536e6a3",
    "Isaac/Props/Sektion_Cabinet/sektion_cabinet_visuals.usd": "e84b1a865595b369546ff9f03728b266925bf1230ecbfe6ad8a5b09f7aa06e29",
    "Isaac/Robots/IsaacSim/Ant/ant.usd": "969d301c47d8a085083be14e5e1905469182cd1a2c77170c1f8370e6f36fd551",
    "Isaac/Robots/IsaacSim/Ant/ant_instanceable.usd": "fe176af183c21949380fffd0aff10c1c58a90b34f602c51c5e3dcb0749ce41a8",
    "Isaac/Robots/IsaacSim/Ant/configuration/ant_instanceable_robot_schema.usd": "1e42dbf45e112b9e24b916b1c6aa96fc352a2e13b4fc20a08f38834ec8bb8e97",
    "Isaac/Robots/IsaacSim/Ant/configuration/ant_robot_schema.usd": "1e42dbf45e112b9e24b916b1c6aa96fc352a2e13b4fc20a08f38834ec8bb8e97",
    "Isaac/Robots/IsaacSim/Humanoid/configuration/humanoid_instanceable_robot_schema.usd": "d9d7a59c7a381dc128d5d9118352ee420f375ad23354590bde20b84ba6589ccd",
    "Isaac/Robots/IsaacSim/Humanoid/configuration/humanoid_robot_schema.usd": "d9d7a59c7a381dc128d5d9118352ee420f375ad23354590bde20b84ba6589ccd",
    "Isaac/Robots/IsaacSim/Humanoid/humanoid.usd": "91ff0ee3ec435cfc836364bb22263abec92ff6c0ef15cccec60a3720acd90b80",
    "Isaac/Robots/IsaacSim/Humanoid/humanoid_instanceable.usd": "91a6d373d36a9f2eb47194d2d5c713ec7cfdbff4edf0c1aafe733fb7bef42aa3"
}


class NoRedirect(HTTPRedirectHandler):
    """Keep all requests on the pinned asset host."""

    def redirect_request(self, *args, **kwargs):
        return None


def fetch(dest: Path) -> int:
    """Verify cached files and return the number of new downloads."""
    opener = build_opener(NoRedirect())
    dest = dest.resolve()
    count = 0
    for relative, expected in SHA256.items():
        path = dest / relative
        if not path.resolve().is_relative_to(dest):
            raise ValueError(f"Asset path escapes destination: {path}")
        if path.exists():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"Cached SHA-256 mismatch: {path}. File left unchanged.")
            continue

        url = ROOT + relative
        try:
            with opener.open(url, timeout=60) as response:
                # The largest pinned file is under 7 MiB.
                data = response.read(8 * 1024 * 1024)
        except (OSError, HTTPException) as exc:
            raise OSError(f"Download failed for {url}: {exc}") from exc
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Downloaded SHA-256 mismatch: {url}. File discarded.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        count += 1
        print(f"Downloaded {relative}", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("assets"), help="Asset root (default: assets)")
    args = parser.parse_args()
    try:
        count = fetch(args.dest)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Verified {len(SHA256)} assets ({count} downloaded, {len(SHA256) - count} cached).")


if __name__ == "__main__":
    main()
