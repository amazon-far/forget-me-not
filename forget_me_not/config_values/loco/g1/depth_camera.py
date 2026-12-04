import dataclasses

from holosoma.config_types.sensor import CameraSensorConfig, SensorMountConfig
from forget_me_not.config_values.loco.g1.camera_mount import head_camera_mount

# Camera quaternions are (w, x, y, z). The camera looks along its -Z axis with +Y up.
zed_waist_depth = CameraSensorConfig(
    mount=SensorMountConfig(
        target_kind="robot_link",
        target="torso_link",
        position=[0.125, 0.025, 0.04],
        orientation=[0.69740924, 0.11670628, -0.11670628, -0.69740924],
    ),
    width=64,
    height=36,
    vertical_fov=72.27,
    near=0.05,
    far=10.0,
    data_types=["depth"],
    update_decimation="10Hz",
)


HEAD_MOUNT = head_camera_mount()
realsense_head_depth = CameraSensorConfig(
    mount=SensorMountConfig(
        target_kind="robot_link",
        target=HEAD_MOUNT.link,
        position=list(HEAD_MOUNT.position),
        orientation=list(HEAD_MOUNT.orientation),
    ),
    width=72,
    height=42,
    vertical_fov=58.0,
    near=0.05,
    far=10.0,
    data_types=["depth"],
    update_decimation="10Hz",
)

# The central 48 x 28 pixels of the head image at the same focal length
realsense_head_depth_narrow = dataclasses.replace(realsense_head_depth, width=48, height=28, vertical_fov=40.56)
