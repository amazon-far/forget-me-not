import dataclasses
from collections import deque
import math
import time

import mujoco
import numpy as np
import torch


DIFFICULTY_STEP = 0.05  # per press of 7 or 8


def depth_panel_image(rendered, observed, noisy, d_min, d_max, scale):
    """Return an RGB image of three depth views [H, W] side by side: rendered, clipped and noisy."""
    def colorize(depth, far):
        t = np.clip((depth - d_min) / (far - d_min), 0.0, 1.0)
        rgb = np.stack(((1.0 - t), 0.85 * (1.0 - t) + 0.15, t), axis=-1)
        # Magenta for a pixel without a return
        rgb[~np.isfinite(depth)] = (0.85, 0.2, 0.7)
        image = (rgb * 255.0).astype(np.uint8)
        return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)

    finite = rendered[np.isfinite(rendered)]
    panels = [colorize(rendered, max(d_max, float(finite.max()) if finite.size else d_max)), colorize(observed, d_max), colorize(noisy, d_max)]
    bar = np.full((panels[0].shape[0], 4, 3), 255, dtype=np.uint8)
    return np.concatenate((panels[0], bar, panels[1], bar, panels[2]), axis=1)


class InteractiveViewer:
    """Viewer loop with key controls for pause, speed, reset, difficulty and the depth panel."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.env = simulator.terrain_manager.env
        self.keys = deque()
        self.paused = False
        self.single_step = False
        self.speed = simulator.simulator_config.viewer.playback_speed
        self.samples = "none"
        self.next_frame_time = 0.0
        self.real_time_start = None
        self.simulated_time = 0.0
        self.real_time_percent = 0.0
        self.initialized_geoms = 0
        self.first_frame = True
        self.show_depth_panel = False
        self._noisy_term = None
        self._noisy_terms: dict = {}
        self.camera_index = 0

    # MuJoCo's simulate UI also toggles a visualization flag on each of these keys.
    # process_keys sets each flag back to the value given here.
    SIMULATE_VIS_TOGGLES = {
        ord("D"): (mujoco.mjtVisFlag.mjVIS_STATIC, 1),
        ord("H"): (mujoco.mjtVisFlag.mjVIS_CONVEXHULL, 0),
        ord("N"): (mujoco.mjtVisFlag.mjVIS_ISLAND, 0),
        ord("P"): (mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT, 0),
        ord("C"): (mujoco.mjtVisFlag.mjVIS_CONTACTPOINT, 0),
    }

    def key_callback(self, keycode):
        if keycode in (ord("P"), ord("N"), ord("H"), ord("R"), ord("D"), ord("C"), ord("5"), ord("6"), ord("7"), ord("8"), ord("9")):
            self.keys.append(keycode)
            return True
        return False

    def _restore_simulate_toggles(self, key):
        with self.simulator.viewer.lock():
            if key in self.SIMULATE_VIS_TOGGLES:
                flag, value = self.SIMULATE_VIS_TOGGLES[key]
                self.simulator.viewer.opt.flags[flag] = value
            elif key == ord("5"):
                self.simulator.viewer.opt.geomgroup[5] = 1

    def process_keys(self):
        while self.keys:
            key = self.keys.popleft()
            if key == ord("P"):
                self.paused = not self.paused
            elif key == ord("N"):
                self.paused = True
                self.single_step = True
            elif key == ord("5"):
                self.speed = max(self.speed / 2.0, 0.0625)
            elif key == ord("6"):
                self.speed = min(self.speed * 2.0, 16.0)
            elif key == ord("H"):
                self.samples = {"none": "actor_obs", "actor_obs": "critic_obs", "critic_obs": "none"}[self.samples]
            elif key == ord("R"):
                self.env.manual_reset_buf[self.simulator.current_world_id] = True
                self.single_step = True
            elif key == ord("D"):
                self.show_depth_panel = not self.show_depth_panel
                if not self.show_depth_panel:
                    self.simulator.viewer.set_images([])
            elif key == ord("C"):
                cameras = self._camera_names()
                if cameras:
                    self.camera_index = (self.camera_index + 1) % len(cameras)
                    self.show_depth_panel = True
            elif key in (ord("7"), ord("8"), ord("9")):
                curriculum = self.env.curriculum_manager.get_term("corridor")
                if curriculum is not None:
                    if key == ord("9"):
                        curriculum.manual_difficulty = None
                    else:
                        manual = self._manual_difficulty(curriculum)
                        difficulty = float(curriculum.difficulty[self.simulator.current_world_id]) if manual is None else manual
                        curriculum.manual_difficulty = min(max(difficulty + (-DIFFICULTY_STEP if key == ord("7") else DIFFICULTY_STEP), 0.0), 1.0)
                        self.env.manual_reset_buf[self.simulator.current_world_id] = True
                        self.single_step = True
            self._restore_simulate_toggles(key)
            if key in (ord("P"), ord("N"), ord("5"), ord("6")):
                self.next_frame_time = 0.0
                self.real_time_start = None
                self.simulated_time = 0.0
                self.real_time_percent = 0.0
            self.update_texts()

    def _manual_difficulty(self, curriculum) -> float | None:
        manual = curriculum.manual_difficulty
        if manual is None:
            return None
        if torch.is_tensor(manual):
            flat = manual.flatten()
            return float(flat[self.simulator.current_world_id % flat.numel()])
        return float(manual)

    def update_texts(self):
        if not self.simulator.show_text_overlay:
            self.simulator.viewer.set_texts([])
            return
        curriculum = self.env.curriculum_manager.get_term("corridor")
        difficulty = "no corridor curriculum"
        difficulty_controls = ""
        if curriculum is not None:
            manual = self._manual_difficulty(curriculum)
            difficulty = f"automatic {float(curriculum.difficulty[self.simulator.current_world_id]):.3f}" if manual is None else f"manual {manual:.3f}"
            difficulty_controls = f"7 easier (-{DIFFICULTY_STEP:g}) | 8 harder (+{DIFFICULTY_STEP:g}) | 9 automatic curriculum\n"
        self.simulator._add_text_overlay(
            f"{'PAUSED' if self.paused else 'PLAYING'} | target {self.speed:g}x | {self.real_time_percent:.0f}% real time | samples: {self.samples}\n"
            f"Corridor: {difficulty}\n"
            "P pause | N single step | 5 slower | 6 faster\n"
            f"H none/actor/critic samples | R reset | C camera: {self._camera_label()} | D depth camera panel: {'on' if self.show_depth_panel else 'off'} | Q camera frustum\n"
            f"{difficulty_controls}"
            "Y camera tracking | G hide menu"
        )

    def draw_samples(self):
        with self.simulator.viewer.lock():
            self.simulator.viewer.user_scn.ngeom = 0
            if self.samples == "none":
                return
            sample_term = self.env.observation_manager._term_instances[self.samples].get("terrain_height_samples")
            if sample_term is None:
                return
            positions = sample_term.world_points[self.simulator.current_world_id].detach().cpu().numpy()
            valid = sample_term.valid[self.simulator.current_world_id].detach().cpu().numpy()
            positions = positions[valid].copy()
            radius = self.simulator.viewer.cam.distance * math.tan(math.radians(self.simulator.root_model.vis.global_.fovy) / 2.0) * self.simulator.simulator_config.viewer.height_sample_pixels / max(self.simulator.viewer.viewport.height, 1)
            positions[:, 2] += radius + 0.01
            count = min(len(positions), self.simulator.viewer.user_scn.maxgeom)
            color = np.array([0.1, 0.9, 1.0, 1.0] if self.samples == "actor_obs" else [1.0, 0.55, 0.1, 1.0], dtype=np.float32)
            while self.initialized_geoms < count:
                mujoco.mjv_initGeom(self.simulator.viewer.user_scn.geoms[self.initialized_geoms], type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], pos=[0, 0, 0], mat=np.eye(3).flatten(), rgba=color)
                self.initialized_geoms += 1
            for index in range(count):
                self.simulator.viewer.user_scn.geoms[index].pos[:] = positions[index]
                self.simulator.viewer.user_scn.geoms[index].size[0] = radius
                self.simulator.viewer.user_scn.geoms[index].rgba[:] = color
            self.simulator.viewer.user_scn.ngeom = count

    def _noise_preview(self, depth_term):
        key = ("noisy", depth_term.sensor)
        if key not in self._noisy_terms:
            from holosoma.config_values.loco.g1.terrain_observation import CAMERA_NOISE_REFERENCE, camera_depth
            from holosoma.managers.observation.terms.camera_depth_grid import CameraDepthGrid

            noisy_reference = CAMERA_NOISE_REFERENCE.get(depth_term.sensor, camera_depth)
            noise = depth_term.noise or noisy_reference.params["noise"]
            cfg = dataclasses.replace(depth_term.cfg, params={**depth_term.cfg.params, "noise": noise})
            self._noisy_terms[key] = CameraDepthGrid(cfg, self.env)
        return self._noisy_terms[key]

    @staticmethod
    def _to_meters(frame, term):
        meters = term.d_min + frame * (term.d_max - term.d_min)
        return torch.where(frame >= 0.999, torch.full_like(meters, float("inf")), meters).detach().cpu().numpy()

    def _camera_names(self):
        cameras = getattr(self.simulator, "sensor_config", None) or {}
        names = [name for name, cam in cameras.items() if "depth" in getattr(cam, "data_types", ()) and self.simulator.sensor_manager.has_camera(name)]
        # Fall back to the sensors of the depth terms
        if not names:
            terms = self.env.observation_manager._term_instances
            names = sorted({t.sensor for group in terms.values() for t in group.values() if hasattr(t, "sensor") and hasattr(t, "d_min") and self.simulator.sensor_manager.has_camera(t.sensor)})
        return names

    def _camera_label(self):
        names = self._camera_names()
        return f"{names[self.camera_index % len(names)]} ({self.camera_index % len(names) + 1}/{len(names)})" if names else "none"

    def _term_for(self, sensor_name):
        terms = self.env.observation_manager._term_instances
        for group in terms.values():
            for term in group.values():
                if getattr(term, "sensor", None) == sensor_name and hasattr(term, "d_min"):
                    return term
        return None

    def _depth_frames(self):
        names = self._camera_names()
        if not names:
            return None
        sensor_name = names[self.camera_index % len(names)]
        depth_term = self._term_for(sensor_name)
        world = self.simulator.current_world_id
        rendered = self.simulator.get_camera_data(sensor_name, "depth")[world, :, :, 0]
        if depth_term is None:
            from holosoma.config_values.loco.g1.terrain_observation import CAMERA_NOISE_REFERENCE, camera_depth
            from holosoma.managers.observation.terms.camera_depth_grid import CameraDepthGrid
            reference = CAMERA_NOISE_REFERENCE.get(sensor_name, camera_depth)
            cfg = dataclasses.replace(reference, params={**reference.params, "sensor": sensor_name, "noise": None})
            depth_term = self._noisy_terms.setdefault(("plain", sensor_name), CameraDepthGrid(cfg, self.env))
            observed = self._to_meters(depth_term._process(rendered[None])[0], depth_term)
        else:
            observed = self._to_meters(depth_term.frames[world, int(depth_term.latency[world])], depth_term)
        preview = self._noise_preview(depth_term)
        noisy = self._to_meters(preview._process(rendered[None])[0], preview)
        return depth_term, rendered.detach().cpu().numpy(), observed, noisy

    def draw_depth(self):
        if not self.show_depth_panel:
            return
        frames = self._depth_frames()
        if frames is None:
            self.show_depth_panel = False
            self.simulator.viewer.set_images([])
            return
        depth_term, rendered, observed, noisy = frames
        viewport = self.simulator.viewer.viewport
        scale = max(1, min(6, (2 * viewport.width // 3) // (3 * rendered.shape[1] + 8)))
        image = depth_panel_image(rendered, observed, noisy, depth_term.d_min, depth_term.d_max, scale)
        margin = 10
        rect = mujoco.MjrRect(viewport.width - image.shape[1] - margin, margin, image.shape[1], image.shape[0])
        self.simulator.viewer.set_images([(rect, image)])

    def render(self, sync_frame_time):
        if self.first_frame:
            self.update_texts()
            self.first_frame = False
        while self.simulator.viewer.is_running():
            self.process_keys()
            self.simulator.root_data = self.simulator.backend.get_render_data(world_id=self.simulator.current_world_id)
            self.simulator.update_viewer_terrain()
            if self.simulator.simulator_config.viewer.enable_tracking:
                with self.simulator.viewer.lock():
                    self.simulator.viewer.cam.lookat[:] = self.simulator.root_data.xpos[self.simulator.body_ids[0]]
            self.draw_samples()
            self.draw_depth()
            self.simulator.viewer.sync()
            now = time.monotonic()
            if self.single_step or (not self.paused and (not sync_frame_time or now >= self.next_frame_time)):
                # Keep the schedule through small overruns and restart it after a long stall
                if self.single_step or not sync_frame_time or self.next_frame_time == 0.0 or now - self.next_frame_time > self.env.dt / self.speed:
                    self.next_frame_time = now
                self.next_frame_time += self.env.dt / self.speed
                self.single_step = False
                if not self.paused:
                    if self.real_time_start is None:
                        self.real_time_start = now
                    else:
                        # One control step passes between two render calls
                        self.simulated_time += self.env.dt
                        if now - self.real_time_start >= 0.5:
                            self.real_time_percent = 100.0 * self.simulated_time / (now - self.real_time_start)
                            self.real_time_start = now
                            self.simulated_time = 0.0
                            self.update_texts()
                return
            time.sleep(0.005 if self.paused else min(0.005, self.next_frame_time - now))
        raise KeyboardInterrupt("MuJoCo viewer closed")
