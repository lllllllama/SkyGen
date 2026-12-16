"""Read and check three-camera, dual-arm HDF5 demonstrations."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .triview import VIEWS


def _decode(raw):
    with Image.open(BytesIO(bytes(raw))) as im:
        if im.format != "JPEG" or im.mode != "RGB" or im.size != (640, 480):
            raise ValueError("Expected a 640x480 JPEG in RGB")
        return np.array(im)


def _vector(group, i):
    return np.concatenate([group[side + field][i] for side in ("left", "right")
                           for field in ("_arm_joint_states", "_ee_joint_states")])


def sample(f, i):
    """Read one training example from an open h5py.File. Exclude terminal padding."""
    n = len(f["state/left_arm_joint_states"])
    if not 0 <= i < n - 1:
        raise IndexError("Expected a nonterminal frame")
    return dict(instruction=f["instruction"].asstr()[()],
                state=_vector(f["state"], i), action=_vector(f["action"], i),
                images={k: _decode(f[f"vision/{k}/colors"][i]) for k in VIEWS})


def verify(path):
    """Check data integrity. Task success must be established by the simulator."""
    with h5py.File(path, "r") as f:
        n = len(f["state/left_arm_joint_states"])
        if (n < 2 or not f["instruction"].asstr()[()].strip() or set(f["vision"]) != set(VIEWS)
                or f["additional_info/frequency"][()] != 25):
            raise ValueError("Invalid episode header")
        for side in ("left", "right"):
            for key, dim in (("arm_joint_states", 6), ("ee_joint_states", 1), ("ee_poses", 7)):
                s, a = [f[f"{group}/{side}_{key}"][:] for group in ("state", "action")]
                if (s.shape != (n, dim) or not np.isfinite(s).all()
                        or not np.array_equal(a, np.vstack([s[1:], s[-1:]]))):
                    raise ValueError(f"Invalid transition {side} {key}")
        unique = {}
        for cam in VIEWS:
            v = f["vision"][cam]
            if (len(v["colors"]) != n or tuple(v["shape"][:]) != (480, 640, 3)
                    or v["extrinsic_matrix"].shape != (n, 4, 4)
                    or v["intrinsic_matrix"].shape != (3, 3)
                    or not np.isfinite(v["intrinsic_matrix"][:]).all()
                    or not np.isfinite(v["extrinsic_matrix"][:]).all()):
                raise ValueError("Invalid camera calibration or frame count")
            seen = set()
            for i in range(0, n, 32):
                for raw in v["colors"][i:i+32]:
                    seen.add(hash(bytes(raw)))
                    _decode(raw)
            if len(seen) < 2:
                raise ValueError("Identical JPEGs across the entire episode for " + cam)
            unique[cam] = len(seen)
        return dict(frames=n, unique=unique, decoded=3*n, size=Path(path).stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    for path in parser.parse_args().episodes:
        print(json.dumps({"file": path.name, **verify(path)}))
