from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None


@unittest.skipUnless(h5py, "requires requirements-robodojo.txt")
class EpisodeTest(unittest.TestCase):
    def test_real_schema_and_alignment(self):
        from skygen.episodes import verify, sample
        from skygen.triview import VIEWS, jpeg

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"episode.hdf5"
            with h5py.File(path, "w") as f:
                f["instruction"] = "Move the objects"
                f["additional_info/frequency"] = 25
                for side in ("left", "right"):
                    for key, dim in (("arm_joint_states",6),("ee_joint_states",1),("ee_poses",7)):
                        data = np.arange(3*dim).reshape(3,dim)
                        f[f"state/{side}_{key}"] = data
                        f[f"action/{side}_{key}"] = data[[1,2,2]]
                for name in VIEWS:
                    v = f.require_group("vision/"+name)
                    v["colors"] = np.asarray([jpeg(np.full((480,640,3), i, np.uint8))
                                              for i in (33, 67, 100)])
                    v["shape"] = [480,640,3]
                    v["intrinsic_matrix"] = np.eye(3)
                    v["extrinsic_matrix"] = np.stack([np.eye(4)]*3)
                pair = sample(f, 0)
                self.assertEqual(pair["instruction"], "Move the objects")
                self.assertEqual(pair["state"].shape, (14,))
                np.testing.assert_array_equal(pair["action"], sample(f, 1)["state"])
                with self.assertRaises(IndexError):
                    sample(f, 2)
            self.assertEqual(verify(path)["decoded"], 9)
            with h5py.File(path, "r+") as f:
                f["action/left_arm_joint_states"][1, 0] = 0
            with self.assertRaisesRegex(ValueError,"Invalid transition"):
                verify(path)


if __name__ == "__main__":
    unittest.main()
