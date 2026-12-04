import torch

from holosoma.managers.observation.base import ObservationTermBase


class CameraDepthGrid(ObservationTermBase):
    """Normalized depth image of a camera, as [num_envs, channels * height * width]."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor = cfg.params["sensor"]
        camera = env.simulator.sensor_config_by_name(self.sensor)
        self.grid_shape = (camera.height, camera.width)
        self.d_min = float(cfg.params["d_min"])
        self.d_max = float(cfg.params["d_max"])
        self.below_min = cfg.params.get("below_min", "clamp")
        assert self.below_min in ("clamp", "invalid"), f"below_min must be clamp or invalid, got {self.below_min!r}"
        self.noise = cfg.params["noise"]
        self.valid_channel = bool(cfg.params.get("valid_channel", False))
        self.channels = 2 if self.valid_channel else 1
        max_latency = 0 if self.noise is None else int(self.noise["latency_range"][1])
        self.frames = torch.ones((env.num_envs, max_latency + 1, *self.grid_shape), device=env.device)
        self.latency = torch.zeros((env.num_envs,), dtype=torch.long, device=env.device)
        self.noise_scale = torch.ones((env.num_envs, 1, 1), device=env.device)
        self.fresh = torch.ones((env.num_envs,), dtype=torch.bool, device=env.device)
        self.frames_seen = 0
        self.env_index = torch.arange(env.num_envs, device=env.device)
        self.rows = torch.arange(self.grid_shape[0], device=env.device)[None, :, None]
        self.cols = torch.arange(self.grid_shape[1], device=env.device)[None, None, :]
        self.reset(None)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = self.env_index
        if env_ids.numel() == 0:
            return
        self.fresh[env_ids] = True
        if self.noise is not None:
            lo, hi = self.noise["latency_range"]
            self.latency[env_ids] = torch.randint(int(lo), int(hi) + 1, (env_ids.numel(),), device=self.env.device)
            lo, hi = self.noise["noise_scale_range"]
            self.noise_scale[env_ids] = lo + (hi - lo) * torch.rand((env_ids.numel(), 1, 1), device=self.env.device)

    def __call__(self, env, **kwargs):
        produced = env.simulator.sensor_manager.frames_produced(self.sensor)
        # The camera renders at a lower rate than the controller, so each frame is processed once
        if produced != self.frames_seen:
            depth = env.simulator.get_camera_data(self.sensor, "depth")[..., 0]
            frame = self._process(depth)
            self.frames = torch.roll(self.frames, shifts=1, dims=1)
            self.frames[:, 0] = frame
            # After a reset, fill the whole latency buffer with the first frame of the new episode
            self.frames[self.fresh] = frame[self.fresh, None]
            self.fresh[:] = False
            self.frames_seen = produced
        frame = self.frames[self.env_index, self.latency].flatten(1)
        if self.valid_channel:
            return torch.cat((frame, (frame < 1.0).to(frame.dtype)), dim=-1)
        return frame

    def _process(self, depth):
        # A hit closer than d_min reads as no return
        if self.below_min == "invalid":
            depth = torch.where(depth < self.d_min, torch.full_like(depth, float("inf")), depth)
        z = depth.clamp(self.d_min, self.d_max)
        if self.noise is not None:
            sigma = (self.noise["std_base"] + self.noise["std_quadratic"] * z * z) * self.noise_scale
            noisy = z + sigma * torch.randn_like(z)
            if self.noise["edge_prob"] > 0.0:
                jump = torch.zeros_like(z)
                jump[:, :, 1:] = (z[:, :, 1:] - z[:, :, :-1]).abs()
                jump[:, :, :-1] = torch.maximum(jump[:, :, :-1], jump[:, :, 1:])
                jump[:, 1:, :] = torch.maximum(jump[:, 1:, :], (z[:, 1:, :] - z[:, :-1, :]).abs())
                jump[:, :-1, :] = torch.maximum(jump[:, :-1, :], (z[:, 1:, :] - z[:, :-1, :]).abs())
                edge = (jump > self.noise["edge_threshold"]) & (torch.rand_like(z) < self.noise["edge_prob"])
                noisy = torch.where(edge, self.d_max, noisy)
            holes = torch.rand_like(z) < self.noise["hole_prob"]
            noisy = torch.where(holes, self.d_max, noisy)
            if self.noise["artifact_count"] > 0:
                num_envs = z.shape[0]
                affected = torch.rand((num_envs,), device=z.device) < self.noise["artifact_prob"]
                for _ in range(int(self.noise["artifact_count"])):
                    size = int(self.noise["artifact_max_size"])
                    h = torch.randint(1, size + 1, (num_envs, 1, 1), device=z.device)
                    w = torch.randint(1, size + 1, (num_envs, 1, 1), device=z.device)
                    r0 = torch.randint(0, self.grid_shape[0], (num_envs, 1, 1), device=z.device)
                    c0 = torch.randint(0, self.grid_shape[1], (num_envs, 1, 1), device=z.device)
                    box = (self.rows >= r0) & (self.rows < r0 + h) & (self.cols >= c0) & (self.cols < c0 + w)
                    noisy = torch.where(box & affected[:, None, None], self.d_max, noisy)
            z = noisy.clamp(self.d_min, self.d_max)
        return (z - self.d_min) / (self.d_max - self.d_min)


class CameraDepthMotion(ObservationTermBase):
    """Return zeros in the shape of the JAX environment's motion image term."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        camera = env.simulator.sensor_config_by_name(cfg.params["sensor"])
        self.grid_shape = (camera.height, camera.width)

    def reset(self, env_ids=None):
        return None

    def __call__(self, env, **kwargs):
        return torch.zeros((env.num_envs, self.grid_shape[0] * self.grid_shape[1]), device=env.device)


class CameraRGBDGrid(ObservationTermBase):
    """Return zeros in the shape of the JAX environment's RGB-D camera term."""

    channels = 4  # [depth | r | g | b]

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        camera = env.simulator.sensor_config_by_name(cfg.params["sensor"])
        self.grid_shape = (camera.height, camera.width)
        if bool(cfg.params.get("valid_channel", False)):
            self.channels = 5  # [depth | valid | r | g | b]

    def reset(self, env_ids=None):
        return None

    def __call__(self, env, **kwargs):
        return torch.zeros((env.num_envs, self.channels * self.grid_shape[0] * self.grid_shape[1]), device=env.device)


class CameraFrameAge(ObservationTermBase):
    """Return zeros in the shape of the JAX environment's frame age term."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

    def reset(self, env_ids=None):
        return None

    def __call__(self, env, **kwargs):
        return torch.zeros((env.num_envs, 1), device=env.device)
