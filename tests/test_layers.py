"""Unit tests for SkyGen Layer 1 (StreamingTeacherActor) and Layer 3 (ObjectCentricExpander)."""
import unittest

import numpy as np

from skygen.async_bus import ActionRequest
from skygen.backend import Actor, EpisodeRecord, EpisodeSpec, StepObs
from skygen.expander import (
    ObjectCentricExpander,
    SeedDemoLibrary,
    SubtaskSegment,
    pose7_to_se3,
    se3_to_pose7,
    synthesize_expanded_trajectory,
    transform_pose_sequence,
)
from skygen.streaming_teacher import (
    StreamingTeacherActor,
    StreamingTeacherConfig,
    strip_privileged_info,
)
from skygen.guards import SmoothHotSwapConfig


class Layer1StreamingTeacherTests(unittest.TestCase):
    def test_streaming_teacher_privileged_decoupling_and_hotswap(self):
        def skill(obs: StepObs, priv, chunk_len: int):
            target = priv["goal_xyz"] if priv else (0.0, 0.0, 0.0)
            regime = "place" if obs.tick >= 4 else "reach"
            chunk = [tuple(float(x) for x in target) for _ in range(chunk_len)]
            return chunk, regime

        teacher = StreamingTeacherActor(
            skill,
            config=StreamingTeacherConfig(
                chunk_len=2,
                use_privileged_teacher=True,
                enable_smooth_hotswap=True,
                hotswap_config=SmoothHotSwapConfig(enabled=True, max_delta_per_step=0.1, max_accel_per_step=0.05, blend_steps=4),
                enable_contact_commit=True,
            ),
        )
        self.assertIsInstance(teacher, Actor)
        guard = teacher.make_guard()
        self.assertTrue(guard.enabled)

        obs0 = StepObs("ep0", 0, 0, 0.0, (0.0, 0.0, 0.0), info={"privileged_state": {"goal_xyz": (0.0, 0.0, 0.0)}})
        req0 = ActionRequest(0, "ep0", 1, 1, 0, 8, "h0", obs0, 0.0)
        rep0 = teacher.request_batch([req0])[0]
        self.assertEqual(rep0.actions[0], (0.0, 0.0, 0.0))

        # Regime transition triggers SmoothHotSwapOTG and bounds step jump!
        obs4 = StepObs("ep0", 0, 4, 0.2, (0.0, 0.0, 0.0), info={"privileged_state": {"goal_xyz": (1.0, 0.0, 0.0)}})
        req1 = ActionRequest(0, "ep0", 1, 2, 4, 12, "h4", obs4, 0.1)
        rep1 = teacher.request_batch([req1])[0]
        self.assertEqual(teacher.hotswaps_triggered, 1)
        self.assertLessEqual(abs(rep1.actions[0][0]), 0.050001)

        # Privileged stripping ensures zero privileged keys remain in persisted dataset record.
        rec = EpisodeRecord(
            episode_id="ep0",
            seed=0,
            slot=0,
            ticks=(0, 1),
            states=((0.0,), (0.1,)),
            actions=((0.1,), (0.1,)),
            commands=((0.1,),),
            sim_times=(0.0, 0.05),
            metadata={"privileged_state": {"secret": 1}, "final_info": {"native_success": True, "privileged_pose": [1, 2]}},
        )
        clean = strip_privileged_info(rec)
        self.assertNotIn("privileged_state", clean.metadata)
        self.assertNotIn("privileged_pose", clean.metadata["final_info"])
        self.assertTrue(clean.metadata["final_info"]["native_success"])
        self.assertTrue(clean.metadata["teacher_privileged_stripped"])


class Layer3ObjectCentricExpanderTests(unittest.TestCase):
    def test_se3_roundtrip_and_rigid_transform_invariance(self):
        # 90-deg rotation around Z + translation
        pose_src = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
        pose_tgt = np.array([0.5, -0.1, 0.3, np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
        m = pose7_to_se3(pose_tgt)
        back = se3_to_pose7(m)
        np.testing.assert_allclose(back[:3], pose_tgt[:3], atol=1e-9)

        # Point 10cm along +X in source object frame must map to 10cm along +Y in 90-deg rotated target frame!
        ee_src = np.array([[0.2, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]])
        ee_tgt = transform_pose_sequence(ee_src, pose_src, pose_tgt)
        np.testing.assert_allclose(ee_tgt[0, :3], [0.5, 0.0, 0.3], atol=1e-9)

    def test_bimanual_parallel_coordination_sequential_scheduling_and_actor_contract(self):
        # Parallel left (3 steps) & right (5 steps) -> synchronized Coordination handoff (2 steps) -> Sequential (2 steps)
        p_id = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        seg_l = SubtaskSegment(
            name="left_grasp",
            kind="parallel",
            arm="left",
            object_key="obj_a",
            obj_pose_src=p_id,
            ee_poses_src=np.tile([0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], (3, 1)),
            gripper_src=np.zeros((3, 1)),
            interp_steps=2,
        )
        seg_r = SubtaskSegment(
            name="right_grasp",
            kind="parallel",
            arm="right",
            object_key="obj_b",
            obj_pose_src=p_id,
            ee_poses_src=np.tile([-0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], (5, 1)),
            gripper_src=np.zeros((5, 1)),
            interp_steps=2,
        )
        seg_coord = SubtaskSegment(
            name="handoff",
            kind="coordination",
            arm="both",
            object_key="obj_a",
            obj_pose_src=p_id,
            ee_poses_src=np.tile([0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], (2, 1)),
            gripper_src=np.array([[0.0, 1.0], [1.0, 0.0]]),
            interp_steps=1,
            replay_exact=True,
        )
        seg_seq = SubtaskSegment(
            name="place",
            kind="sequential",
            arm="right",
            object_key="obj_b",
            obj_pose_src=p_id,
            ee_poses_src=np.tile([-0.2, 0.1, 0.15, 1.0, 0.0, 0.0, 0.0], (2, 1)),
            gripper_src=np.ones((2, 1)),
            interp_steps=1,
        )
        lib = SeedDemoLibrary(arm_names=("left", "right"), demos=((seg_l, seg_r, seg_coord, seg_seq),))
        expander = ObjectCentricExpander(lib, chunk_len=8)
        self.assertIsInstance(expander, Actor)

        obs = StepObs(
            "bi_0",
            0,
            0,
            0.0,
            (0.0,) * 16,
            info={
                "seed": 7,
                "target_object_poses": {
                    "obj_a": (0.05, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                    "obj_b": (0.0, 0.05, 0.0, 1.0, 0.0, 0.0, 0.0),
                },
                "initial_arm_poses": {
                    "left": (0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0),
                    "right": (0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0),
                },
            },
        )
        req = ActionRequest(0, "bi_0", 1, 1, 0, 16, "hb", obs, 0.0)
        rep = expander.request_batch([req])[0]
        self.assertEqual(len(rep.actions), 8)
        self.assertEqual(len(rep.actions[0]), 16)
        # Parallel stage took max(3+2, 5+2)=7 steps; coord took 1+2=3; seq took 1+2=3 -> total 13 steps!
        traj = synthesize_expanded_trajectory(
            lib.demos[0],
            obs.info["target_object_poses"],
            obs.info["initial_arm_poses"],
            lib.arm_names,
        )
        self.assertEqual(traj.shape, (13, 16))
        # Final right-arm pose reflects +0.05 Y target shift of obj_b!
        np.testing.assert_allclose(traj[-1, 8:11], [-0.2, 0.15, 0.15], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
