"""Second pass. Render a verified episode without advancing its physics clock."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from .generate import verify
from .stack import SCENE, STEPS


class Camera:
    def __init__(self, width, height):
        self.model = mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=height, width=width)

    def frame(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="overview")
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def export(part, index, out):
    with np.load(part, allow_pickle=False) as data:
        row = {key: data[key][index] for key in data}
    verify(row, int(row["seed"]))
    camera = Camera(320, 240)
    try:
        rgb = np.stack([camera.frame(q).copy() for q in row["state"][:-1]])
    finally:
        camera.close()
    with out.open("xb") as file:
        np.savez_compressed(file, **row, rgb=rgb, frame_index=np.arange(STEPS),
                            instruction="Stack the blue block on the orange block.")
    with np.load(out, allow_pickle=False) as data:
        if not np.array_equal(data["rgb"], rgb) or not np.array_equal(data["t"], row["t"]):
            raise ValueError("RGB readback mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.part, args.index, args.out)
