import json
import math
from pathlib import Path
import tempfile
import unittest

from skygen.native import (
    DEFAULT_CAMERAS,
    DOF,
    STAGES,
    CameraSample,
    JsonFileStore,
    NativeCollector,
    NativeConfig,
    NativeError,
    canonical_checksum,
    verify_episode_payload,
)


class FakeClock:
    """Deterministic nanosecond clock for verifying exact 6-stage timings."""

    def __init__(self) -> None:
        self.now_ns = 1_000_000

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(round(ms * 1_000_000))


class FakeDualArmEnv:
    """Synthetic RoboDojo-style dual-arm stack_blocks environment with fault hooks."""

    def __init__(self, clock: FakeClock, *, steps_to_finish: int = 5, substeps: int = 10, **faults) -> None:
        self.clock = clock
        self.steps_to_finish = steps_to_finish
        self.substeps = substeps
        self.faults = faults
        self.state = [0.0] * DOF
        self.state[6] = self.state[13] = 1.0
        self.step_idx = self.physics_step = self.frame_id = 0
        self.episode_id = ""

    def reset(self, episode_id: str, seed: int | None):
        self.clock.advance_ms(5.0)
        if self.faults.get("reset_raises"):
            raise RuntimeError("injected reset failure")
        self.episode_id, self.step_idx, self.physics_step = episode_id, 0, 0
        self.frame_id = 100 * ((seed or 0) + 1)
        base = 0.05 * (seed or 0)
        self.state = [base + 0.01 * i for i in range(DOF)]
        self.state[6] = self.state[13] = 1.0
        if "bad_reset_state" in self.faults:
            return {"state": self.faults["bad_reset_state"], "physics_step": self.physics_step}
        return {"state": list(self.state), "physics_step": self.physics_step, "info": {"seed": seed}}

    def step(self, command: tuple[float, ...]):
        self.clock.advance_ms(4.0)
        if self.faults.get("step_raises_at") == self.step_idx:
            raise RuntimeError("injected step failure")
        applied = list(command)
        if self.faults.get("clamp_step") == self.step_idx:
            applied[0] = round(applied[0] * 0.8, 6)
        # PD-like lag ensures state[t], command[t], and action[t]=state[t+1] stay distinct.
        nxt = [round(self.state[i] + 0.5 * (applied[i] - self.state[i]), 6) for i in range(DOF)]
        nxt[6], nxt[13] = min(1.0, max(0.0, nxt[6])), min(1.0, max(0.0, nxt[13]))
        self.state = nxt
        self.step_idx += 1
        self.physics_step += self.faults.get("bad_substeps_at", {}).get(self.step_idx, self.substeps)
        if self.faults.get("bad_state_at") == self.step_idx:
            bad = list(self.state)
            bad[3] = float("nan")
            return {"state": bad, "physics_step": self.physics_step}
        done = self.step_idx >= self.steps_to_finish and not self.faults.get("never_terminate")
        succ = self.faults.get("task_success", True) if (done or self.faults.get("early_success_at") == self.step_idx) else False
        return {
            "state": list(self.state), "physics_step": self.physics_step,
            "terminated": done, "truncated": False, "success": succ,
            "applied_command": applied if self.faults.get("clamp_step") == self.step_idx - 1 else None,
            "info": {"step_idx": self.step_idx},
        }

    def render(self):
        self.clock.advance_ms(3.0)
        if self.faults.get("render_raises_at") == self.step_idx:
            raise RuntimeError("injected render failure")
        self.frame_id += 1
        frames = {}
        for idx, cam in enumerate(DEFAULT_CAMERAS):
            fid, cstep, valid, cal = self.frame_id, self.physics_step, True, f"{cam}_cal_v1"
            if self.faults.get("future_cam_at") == self.step_idx and cam == "head":
                cstep = self.physics_step + 1
            if self.faults.get("lag_cam_at") == self.step_idx and cam == "left_wrist":
                cstep = max(0, self.physics_step - self.faults.get("lag_amount", 2))
            if self.faults.get("skew_cam_at") == self.step_idx and cam == "right_wrist":
                cstep = max(0, self.physics_step - self.faults.get("skew_amount", 2))
            if self.faults.get("freeze_cam_at") == self.step_idx and cam == "left_wrist":
                fid, cstep = self.frame_id - 1, max(0, self.physics_step - self.substeps)
            if self.faults.get("invalid_cam_at") == self.step_idx and cam == "head":
                valid = False
            if self.faults.get("cal_change_at") == self.step_idx and cam == "head":
                cal = "head_cal_v2"
            raw_bytes = f"{self.episode_id}:{cam}:{fid}:{cstep}:{idx}".encode("utf-8")
            frames[cam] = {
                "name": cam, "frame_id": fid, "capture_physics_step": cstep,
                "valid": valid, "calibration_id": cal, "payload": raw_bytes,
            }
        if self.faults.get("drop_cam_at") == self.step_idx:
            frames.pop("right_wrist")
        if self.faults.get("extra_cam_at") == self.step_idx:
            frames["overhead"] = CameraSample("overhead", self.frame_id, self.physics_step)
        if self.faults.get("return_sequence"):
            return [CameraSample(c, v["frame_id"], v["capture_physics_step"], v["valid"], v["calibration_id"], "d")
                    for c, v in frames.items()]
        return frames


class FakeExpert:
    """Deterministic 14-D stack_blocks expert callback with optional fault injection."""

    def __init__(self, clock: FakeClock, **faults) -> None:
        self.clock = clock
        self.faults = faults
        self.reset_called = 0

    def on_reset(self, obs) -> None:
        self.clock.advance_ms(1.0)
        self.reset_called += 1
        if self.faults.get("mutate_obs"):
            obs.cameras.clear()
            obs.info["tampered"] = True

    def __call__(self, obs):
        self.clock.advance_ms(2.0)
        if self.faults.get("mutate_obs"):
            obs.cameras.clear()
            obs.info["tampered"] = True
        if self.faults.get("plan_raises_at") == obs.control_step:
            raise RuntimeError("injected planner failure")
        if self.faults.get("abort_at") == obs.control_step:
            return {"abort": True, "reason": "ik_unreachable"}
        if self.faults.get("none_at") == obs.control_step:
            return None
        if self.faults.get("bad_cmd_at") == obs.control_step:
            return self.faults["bad_cmd_value"]
        k = obs.control_step + 1
        cmd = [round(obs.state[i] + 0.2 + 0.01 * k, 6) for i in range(DOF)]
        cmd[6] = 0.2 if k >= 2 else 0.8
        cmd[13] = 0.1 if k >= 3 else 0.9
        return cmd


class TimedJsonStore(JsonFileStore):
    """JsonFileStore subclass with deterministic clock advance and fault injection."""

    def __init__(self, root: Path, clock: FakeClock, **faults) -> None:
        super().__init__(root)
        self.clock = clock
        self.faults = faults

    def write(self, episode_id: str, payload: dict) -> Path:
        self.clock.advance_ms(6.0)
        if self.faults.get("write_raises"):
            raise OSError("injected disk full")
        ref = super().write(episode_id, payload)
        mode = self.faults.get("corrupt_after_write")
        if mode == "truncate":
            ref.write_text('{"schema": ', encoding="utf-8")
        elif mode == "bitflip":
            data = json.loads(ref.read_text(encoding="utf-8"))
            data["states"][0][0] += 0.123
            ref.write_text(json.dumps(data), encoding="utf-8")
        elif mode == "swap_action_with_command_and_rehash":
            data = json.loads(ref.read_text(encoding="utf-8"))
            data["actions"] = list(data["commands"])
            body = {k: v for k, v in data.items() if k != "checksum_sha256"}
            data["checksum_sha256"] = canonical_checksum(body)
            ref.write_text(json.dumps(data), encoding="utf-8")
        return ref

    def readback(self, ref: Path) -> dict:
        self.clock.advance_ms(1.5)
        if self.faults.get("readback_raises"):
            raise OSError("injected readback IO error")
        return super().readback(ref)

    def commit(self, ref: Path) -> Path:
        self.clock.advance_ms(0.5)
        if self.faults.get("commit_raises"):
            raise OSError("injected commit rename error")
        return super().commit(ref)


class TestNativeHappyPath(unittest.TestCase):
    def test_single_episode_disk_roundtrip_and_semantics(self):
        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=5, clamp_step=2)
        with tempfile.TemporaryDirectory() as td:
            driver = NativeCollector(
                reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock),
                store=TimedJsonStore(Path(td), clock), clock_ns=clock,
            )
            rep = driver.collect_episode("ep_0001", seed=7)
            self.assertTrue(rep["succeeded"], rep["failure_detail"])
            self.assertEqual((rep["status"], rep["task"], rep["num_steps"], rep["command_overrides"]),
                             ("ok", "stack_blocks", 5, 1))
            self.assertEqual(rep["provenance"], "injected_external_unverified")
            self.assertTrue(rep["audit"]["ok"])
            self.assertEqual((rep["audit"]["physics_step_start"], rep["audit"]["physics_step_end"]), (0, 50))
            self.assertEqual((rep["audit"]["observed_substeps_min"], rep["audit"]["observed_substeps_max"]), (10, 10))
            self.assertEqual((rep["audit"]["max_camera_lag_substeps"], rep["audit"]["max_camera_skew_substeps"]), (0, 0))

            # Exact 6-stage deterministic timings (write folds commit: 6.0 + 0.5 = 6.5 ms)
            self.assertEqual(tuple(rep["timings"].keys()), STAGES)
            expected = dict(reset=(1, 5.0), plan=(5, 10.0), step=(5, 20.0), render=(6, 18.0), write=(1, 6.5), readback=(1, 1.5))
            for stage, (calls, total_ms) in expected.items():
                self.assertEqual(rep["timings"][stage]["calls"], calls, stage)
                self.assertEqual(rep["timings"][stage]["total_ms"], total_ms, stage)
            self.assertEqual(rep["wall_ms"], 61.0)
            self.assertTrue(json.dumps(rep))

            # Only final .json exists on disk; no leftover .tmp
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["ep_0001.json"])
            loaded = json.loads((Path(td) / "ep_0001.json").read_text(encoding="utf-8"))
            self.assertTrue(verify_episode_payload(loaded, driver.config)["ok"])
            self.assertEqual((loaded["dof"], loaded["action_semantics"], loaded["command_semantics"]),
                             (DOF, "next_state", "applied_env_command"))
            self.assertEqual((len(loaded["states"]), len(loaded["commands"]), len(loaded["actions"])), (6, 5, 5))
            self.assertEqual(loaded["physics_steps"], [0, 10, 20, 30, 40, 50])
            for t in range(5):
                s_t, c_t, a_t, s_next = (
                    loaded["states"][t], loaded["commands"][t], loaded["actions"][t], loaded["states"][t + 1]
                )
                self.assertEqual(a_t, s_next)
                self.assertNotEqual(c_t, s_t)
                self.assertNotEqual(c_t, a_t)
                self.assertNotEqual(s_t, a_t)

    def test_plan_reset_sequence_cameras_and_observation_isolation(self):
        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=3, return_sequence=True)
        expert = FakeExpert(clock, mutate_obs=True)
        driver = NativeCollector(
            reset=env.reset, step=env.step, render=env.render, plan=expert,
            plan_reset=expert.on_reset, clock_ns=clock,
        )
        rep = driver.collect_episode("ep_iso", seed=1)
        self.assertTrue(rep["succeeded"], rep["failure_detail"])
        self.assertEqual(expert.reset_called, 1)
        self.assertEqual(rep["timings"]["plan"]["calls"], 4)  # 1 plan_reset + 3 step plans
        self.assertIn("ep_iso", driver.store.committed)

    def test_stop_on_success_and_configurable_camera_lag(self):
        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=10, early_success_at=2, lag_cam_at=2, lag_amount=2)
        cfg = NativeConfig(stop_on_success=True, max_camera_lag_substeps=2, max_camera_skew_substeps=2)
        driver = NativeCollector(
            reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), config=cfg, clock_ns=clock,
        )
        rep = driver.collect_episode("ep_lag_ok", seed=2)
        self.assertTrue(rep["succeeded"], rep["failure_detail"])
        self.assertEqual((rep["num_steps"], rep["terminal_reason"]), (2, "success"))
        self.assertEqual((rep["audit"]["max_camera_lag_substeps"], rep["audit"]["max_camera_skew_substeps"]), (2, 2))


class TestValidationAndAlignmentFaults(unittest.TestCase):
    def test_invalid_14d_vectors_rejected(self):
        bad_cmds = [
            ("wrong_len", [0.0] * 13, "invalid_vector"),
            ("nan", [0.0] * 5 + [float("nan")] + [0.5] + [0.0] * 6 + [0.5], "invalid_vector"),
            ("inf", [math.inf] + [0.0] * 5 + [0.5] + [0.0] * 6 + [0.5], "invalid_vector"),
            ("bool", [True] + [0.0] * 5 + [0.5] + [0.0] * 6 + [0.5], "invalid_vector"),
            ("gripper_oob", [0.0] * 6 + [1.2] + [0.0] * 6 + [0.5], "out_of_bounds"),
        ]
        for name, bad_vec, code in bad_cmds:
            with self.subTest(name=name):
                clock = FakeClock()
                env = FakeDualArmEnv(clock, steps_to_finish=3)
                driver = NativeCollector(
                    reset=env.reset, step=env.step, render=env.render,
                    plan=FakeExpert(clock, bad_cmd_at=1, bad_cmd_value=bad_vec), clock_ns=clock,
                )
                rep = driver.collect_episode(f"ep_{name}", seed=0)
                self.assertFalse(rep["succeeded"])
                self.assertEqual(rep["failure_code"], code)
                self.assertEqual(driver.store.committed, {})

        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=3, bad_state_at=2)
        driver = NativeCollector(reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), clock_ns=clock)
        rep = driver.collect_episode("ep_bad_state", seed=0)
        self.assertFalse(rep["succeeded"])
        self.assertEqual(rep["failure_code"], "invalid_vector")

    def test_physics_step_faults(self):
        for label, bad_delta in (("wrong_substeps", 9), ("zero_delta", 0), ("backward_delta", -5)):
            with self.subTest(label=label):
                clock = FakeClock()
                env = FakeDualArmEnv(clock, steps_to_finish=4, bad_substeps_at={2: bad_delta})
                driver = NativeCollector(
                    reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), clock_ns=clock
                )
                rep = driver.collect_episode(f"ep_{label}", seed=0)
                self.assertFalse(rep["succeeded"])
                self.assertEqual(rep["failure_code"], "alignment_error")
                self.assertFalse(rep["audit"]["ok"])
                self.assertEqual(driver.store.committed, {})

    def test_camera_alignment_faults(self):
        cases = [
            ("future_frame", dict(future_cam_at=2), "future_frame"),
            ("lag_exceeded", dict(lag_cam_at=2, lag_amount=1), "lag_exceeded"),
            ("frozen_frame", dict(freeze_cam_at=2), "stale_frame_id"),
            ("invalid_frame", dict(invalid_cam_at=1), "invalid_frame"),
            ("missing_camera", dict(drop_cam_at=1), "camera_missing"),
            ("extra_camera", dict(extra_cam_at=1), "camera_unexpected"),
            ("calibration_drift", dict(cal_change_at=2), "calibration_changed"),
            ("skew_exceeded", dict(skew_cam_at=2, skew_amount=2), "camera_skew_exceeded"),
        ]
        for label, faults, needle in cases:
            with self.subTest(label=label):
                clock = FakeClock()
                cfg = NativeConfig(max_camera_lag_substeps=2 if label == "skew_exceeded" else 0)
                env = FakeDualArmEnv(clock, steps_to_finish=4, **faults)
                driver = NativeCollector(
                    reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), config=cfg, clock_ns=clock
                )
                rep = driver.collect_episode(f"ep_{label}", seed=0)
                self.assertFalse(rep["succeeded"])
                self.assertEqual(rep["failure_code"], "alignment_error")
                self.assertIn(needle, rep["failure_detail"] or "")
                self.assertEqual(driver.store.committed, {})

    def test_unsafe_episode_id_and_invalid_config(self):
        for kwargs in (dict(max_steps=0), dict(cameras=("head", "head")), dict(gripper_bounds=(1.0, 0.0))):
            with self.assertRaises(ValueError):
                NativeConfig(**kwargs)
        clock = FakeClock()
        env = FakeDualArmEnv(clock)
        driver = NativeCollector(reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), clock_ns=clock)
        for bad_id in ("../escape", "sub/ep", "", ".."):
            rep = driver.collect_episode(bad_id, seed=0)
            self.assertFalse(rep["succeeded"])
            self.assertEqual(rep["failure_code"], "invalid_episode_id")


class TestFailureSemanticsAndFaultInjection(unittest.TestCase):
    def test_task_failure_timeout_and_planner_abort(self):
        cases = [
            ("task_failed", dict(task_success=False), {}, "task_failed"),
            ("timeout", dict(never_terminate=True), {}, "max_steps_exceeded"),
            ("planner_abort", {}, dict(abort_at=2), "planner_aborted"),
            ("planner_none", {}, dict(none_at=1), "planner_aborted"),
        ]
        for label, env_f, exp_f, expected_code in cases:
            with self.subTest(label=label):
                clock = FakeClock()
                env = FakeDualArmEnv(clock, steps_to_finish=4, **env_f)
                with tempfile.TemporaryDirectory() as td:
                    driver = NativeCollector(
                        reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock, **exp_f),
                        store=TimedJsonStore(Path(td), clock), config=NativeConfig(max_steps=4), clock_ns=clock,
                    )
                    rep = driver.collect_episode(f"ep_{label}", seed=0)
                    self.assertFalse(rep["succeeded"])
                    self.assertEqual(rep["failure_code"], expected_code)
                    self.assertIsNone(rep["artifact_ref"])
                    self.assertEqual((rep["timings"]["write"]["calls"], rep["timings"]["readback"]["calls"]), (0, 0))
                    self.assertEqual(list(Path(td).iterdir()), [])

    def test_stage_exceptions_recorded_and_cleaned_up(self):
        cases = [
            ("reset", dict(reset_raises=True), {}, {}, "reset_error"),
            ("plan", {}, dict(plan_raises_at=1), {}, "plan_error"),
            ("step", dict(step_raises_at=1), {}, {}, "step_error"),
            ("render", dict(render_raises_at=1), {}, {}, "render_error"),
            ("write", {}, {}, dict(write_raises=True), "write_error"),
            ("readback", {}, {}, dict(readback_raises=True), "readback_error"),
            ("commit", {}, {}, dict(commit_raises=True), "commit_error"),
        ]
        for stage, env_f, exp_f, store_f, expected_code in cases:
            with self.subTest(stage=stage):
                clock = FakeClock()
                env = FakeDualArmEnv(clock, steps_to_finish=3, **env_f)
                with tempfile.TemporaryDirectory() as td:
                    driver = NativeCollector(
                        reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock, **exp_f),
                        store=TimedJsonStore(Path(td), clock, **store_f), clock_ns=clock,
                    )
                    rep = driver.collect_episode(f"ep_err_{stage}", seed=0)
                    self.assertFalse(rep["succeeded"])
                    self.assertEqual(rep["failure_code"], expected_code)
                    self.assertIsNone(rep["artifact_ref"])
                    timing_stage = "write" if stage == "commit" else stage
                    self.assertGreaterEqual(rep["timings"][timing_stage]["calls"], 1)
                    self.assertGreater(rep["timings"][timing_stage]["total_ms"], 0.0)
                    self.assertEqual(list(Path(td).iterdir()), [])

    def test_readback_corruption_and_standalone_label_audit(self):
        for mode, code in (
            ("truncate", "readback_corrupt"),
            ("bitflip", "readback_checksum"),
            ("swap_action_with_command_and_rehash", "readback_checksum"),
        ):
            with self.subTest(mode=mode):
                clock = FakeClock()
                env = FakeDualArmEnv(clock, steps_to_finish=3)
                with tempfile.TemporaryDirectory() as td:
                    driver = NativeCollector(
                        reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock),
                        store=TimedJsonStore(Path(td), clock, corrupt_after_write=mode), clock_ns=clock,
                    )
                    rep = driver.collect_episode(f"ep_{mode}", seed=0)
                    self.assertFalse(rep["succeeded"])
                    self.assertEqual(rep["failure_code"], code)
                    self.assertIsNone(rep["artifact_ref"])
                    self.assertEqual(list(Path(td).iterdir()), [])

        # Standalone audit catches action[t] != state[t+1] even with a freshly recomputed checksum.
        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=3)
        driver = NativeCollector(reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock), clock_ns=clock)
        self.assertTrue(driver.collect_episode("ep_good", seed=0)["succeeded"])
        data = json.loads(driver.store.committed["ep_good"].decode("utf-8"))
        data["actions"] = list(data["commands"])
        data["checksum_sha256"] = canonical_checksum({k: v for k, v in data.items() if k != "checksum_sha256"})
        with self.assertRaises(NativeError) as ctx:
            verify_episode_payload(data, driver.config)
        self.assertEqual(ctx.exception.code, "readback_label_mismatch")

    def test_duplicate_episode_id_refuses_overwrite(self):
        clock = FakeClock()
        env = FakeDualArmEnv(clock, steps_to_finish=2)
        with tempfile.TemporaryDirectory() as td:
            driver = NativeCollector(
                reset=env.reset, step=env.step, render=env.render, plan=FakeExpert(clock),
                output_dir=td, clock_ns=clock,
            )
            self.assertTrue(driver.collect_episode("ep_dup", seed=1)["succeeded"])
            first_bytes = (Path(td) / "ep_dup.json").read_bytes()
            r2 = driver.collect_episode("ep_dup", seed=2)
            self.assertFalse(r2["succeeded"])
            self.assertEqual(r2["failure_code"], "duplicate_episode")
            self.assertEqual((Path(td) / "ep_dup.json").read_bytes(), first_bytes)

    def test_mixed_batch_accounting_includes_failed_timings(self):
        clock = FakeClock()
        plan_by_ep = {
            "ep_ok_1": {},
            "ep_fail_task": dict(task_success=False),
            "ep_fail_cam": dict(future_cam_at=2),
            "ep_fail_rb": dict(corrupt_after_write="bitflip"),
            "ep_ok_2": {},
        }
        state = {"env": None, "store_fault": {}}

        with tempfile.TemporaryDirectory() as td:
            def reset_cb(ep_id, seed):
                f = plan_by_ep[ep_id]
                state["store_fault"] = {k: v for k, v in f.items() if k == "corrupt_after_write"}
                env_f = {k: v for k, v in f.items() if k != "corrupt_after_write"}
                state["env"] = FakeDualArmEnv(clock, steps_to_finish=3, **env_f)
                return state["env"].reset(ep_id, seed)

            class DynamicStore(TimedJsonStore):
                def write(self, episode_id, payload):
                    self.faults = state["store_fault"]
                    return super().write(episode_id, payload)

            driver = NativeCollector(
                reset=reset_cb, step=lambda cmd: state["env"].step(cmd),
                render=lambda: state["env"].render(), plan=FakeExpert(clock),
                store=DynamicStore(Path(td), clock), clock_ns=clock,
            )
            batch = driver.collect_batch([(ep_id, i) for i, ep_id in enumerate(plan_by_ep)])
            self.assertEqual((batch["attempted"], batch["succeeded"], batch["failed"], batch["success_rate"]), (5, 2, 3, 0.4))
            self.assertEqual(batch["failure_reasons"], {"task_failed": 1, "alignment_error": 1, "readback_checksum": 1})
            self.assertEqual(batch["total_steps_accepted"], 6)
            self.assertGreater(batch["total_steps_executed"], batch["total_steps_accepted"])
            self.assertEqual(batch["timings"]["reset"]["calls"], 5)
            self.assertEqual((batch["timings"]["write"]["calls"], batch["timings"]["readback"]["calls"]), (3, 3))
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["ep_ok_1.json", "ep_ok_2.json"])
            self.assertTrue(json.dumps(batch))


if __name__ == "__main__":
    unittest.main()
