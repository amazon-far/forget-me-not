"""Observation presets of the stepping stones tasks for the G1 robot."""

from dataclasses import replace

from holosoma.config_types.observation import ObsTermCfg
from holosoma.config_values.loco.g1.observation import g1_29dof_loco_single_wolinvel


terrain_front = ObsTermCfg(
    func="forget_me_not.managers.observation.terms.terrain_height_samples:TerrainHeightSamples",
    params={"x_min": 0.1, "x_max": 1.6, "half_width": 0.6, "spacing": 0.1, "fov_degrees": 100.0},
)

terrain_oracle = replace(terrain_front, params={**terrain_front.params, "x_min": -1.6, "fov_degrees": 180.0})

g1_corridor_blind = replace(
    g1_29dof_loco_single_wolinvel,
    groups={
        "actor_obs": g1_29dof_loco_single_wolinvel.groups["actor_obs"],
        "critic_obs": replace(
            g1_29dof_loco_single_wolinvel.groups["critic_obs"],
            terms={
                **g1_29dof_loco_single_wolinvel.groups["critic_obs"].terms,
                "terrain_height_samples": terrain_oracle,
                "penalty_scale": ObsTermCfg(func="holosoma.managers.observation.terms.locomotion:penalty_scale"),
            },
        ),
    },
)

g1_corridor_front = replace(
    g1_corridor_blind,
    groups={
        **g1_corridor_blind.groups,
        "actor_obs": replace(g1_corridor_blind.groups["actor_obs"], terms={**g1_corridor_blind.groups["actor_obs"].terms, "terrain_height_samples": terrain_front}),
    },
)

g1_corridor_oracle = replace(
    g1_corridor_blind,
    groups={
        **g1_corridor_blind.groups,
        "actor_obs": replace(g1_corridor_blind.groups["actor_obs"], terms={**g1_corridor_blind.groups["actor_obs"].terms, "terrain_height_samples": terrain_oracle}),
    },
)

# The policy observes the memory that it wrote with its last action
memory_actions = ObsTermCfg(func="holosoma.managers.observation.terms.locomotion:memory_actions")



def with_memory_actions(preset):
    return replace(preset, groups={name: replace(group, terms={**group.terms, "memory_actions": memory_actions}) for name, group in preset.groups.items()})


g1_corridor_front_memory_actions = with_memory_actions(g1_corridor_front)

# Waist depth camera (ZED X Mini), declared as --sensor.waist_depth:g1-zed-waist-depth
camera_depth = ObsTermCfg(
    func="holosoma.managers.observation.terms.camera_depth_grid:CameraDepthGrid",
    params={
        "sensor": "waist_depth",
        "d_min": 0.1,
        "d_max": 3.0,
        "noise": {
            "std_base": 0.005,  # m
            "std_quadratic": 0.007,  # 1/m, std = base + quadratic * z^2
            "noise_scale_range": [0.5, 1.5],
            "hole_prob": 0.01,
            "artifact_prob": 0.3,
            "artifact_count": 2,
            "artifact_max_size": 6,  # pixels
            "edge_prob": 0.5,
            "edge_threshold": 0.1,  # m
            "latency_range": [0, 1],  # frames at the camera rate
        },
    },
)
camera_depth_clean = replace(camera_depth, params={**camera_depth.params, "noise": None})

# Head depth camera (RealSense D435i), sensor head_depth with the preset g1-realsense-head-depth
camera_depth_head = ObsTermCfg(
    func="holosoma.managers.observation.terms.camera_depth_grid:CameraDepthGrid",
    params={
        "sensor": "head_depth",
        "d_min": 0.2,
        "d_max": 4.0,
        "below_min": "invalid",  # clamp, invalid
        "noise": {
            "std_base": 0.002,
            "std_quadratic": 0.005,
            "noise_scale_range": [0.5, 1.5],
            "hole_prob": 0.01,
            "artifact_prob": 0.3,
            "artifact_count": 2,
            "artifact_max_size": 6,
            "edge_prob": 0.5,
            "edge_threshold": 0.1,
            "latency_range": [0, 1],
        },
    },
)
camera_depth_head_clean = replace(camera_depth_head, params={**camera_depth_head.params, "noise": None})
CAMERA_NOISE_REFERENCE = {"waist_depth": camera_depth, "head_depth": camera_depth_head}

g1_corridor_depth = replace(
    g1_corridor_blind,
    groups={
        **g1_corridor_blind.groups,
        "actor_obs": replace(g1_corridor_blind.groups["actor_obs"], terms={**g1_corridor_blind.groups["actor_obs"].terms, "camera_depth": camera_depth}),
    },
)
g1_corridor_depth_clean = replace(
    g1_corridor_blind,
    groups={
        **g1_corridor_blind.groups,
        "actor_obs": replace(g1_corridor_blind.groups["actor_obs"], terms={**g1_corridor_blind.groups["actor_obs"].terms, "camera_depth": camera_depth_clean}),
    },
)
g1_corridor_depth_critic_both = replace(
    g1_corridor_depth,
    groups={
        **g1_corridor_depth.groups,
        "critic_obs": replace(g1_corridor_depth.groups["critic_obs"], terms={**g1_corridor_depth.groups["critic_obs"].terms, "camera_depth": camera_depth}),
    },
)
g1_corridor_depth_critic_depth = replace(
    g1_corridor_depth,
    groups={
        **g1_corridor_depth.groups,
        "critic_obs": replace(
            g1_corridor_depth.groups["critic_obs"],
            terms={**{k: v for k, v in g1_corridor_depth.groups["critic_obs"].terms.items() if k != "terrain_height_samples"}, "camera_depth": camera_depth},
        ),
    },
)

g1_corridor_depth_clean_memory_actions = with_memory_actions(g1_corridor_depth_clean)
