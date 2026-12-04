from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from holosoma import robot_profile
from holosoma.config_types import legacy_stool
from forget_me_not.environments.jax.carry_box import _quat_mul, rotate, yaw_quat
from forget_me_not.environments.jax import gait_quality as gait_quality_module
from forget_me_not.environments.jax import time_neutral as time_neutral_module

# Same value as TURNED_KEY of commands.py, which this module cannot import without a cycle
TURNED_KEY = "command_turned"

# Params of the command term: the name of the box in the scene and the dict for PickupParams
OBJECT_PARAM = "pickup_box"
PARAMS_PARAM = "pickup"

PICKED_KEY = "pickup_picked"
MT_BOX_KEY = "mt_box"
PHYSICS_KEY = "pickup_physics"  # [N, 16], one column per name in PHYSICS_COLUMNS
PICK_COUNT_KEY = "pickup_pick_count"
PLACED_KEY = "pickup_placed"
PLACE_COUNT_KEY = "pickup_place_count"
HOME_MAT_KEY = "pickup_home_mat"  # [N, 7] center xyz, half sizes xyz, yaw
ROBOT_ON_MAT_KEY = "pickup_robot_on_mat"
PLACE_REST_D2_KEY = "pickup_place_rest_d2"
REST_KEY = "pickup_rest"  # [N, 4] center xyz, yaw
HALF_KEY = "pickup_half"
MASS_KEY = "pickup_mass"
TARGET_KEY = "pickup_target"  # place target on the floor, world frame
SUPPORT_KEY = "pickup_support"
START_KEY = "pickup_start"  # index into START_TYPES
HELPER_T_KEY = "pickup_helper_t"
PICK_STEP_KEY = "pickup_pick_step"
DROPPED_KEY = "pickup_dropped"
RISE_TOP_KEY = "pickup_rise_top"
START_POSE_KEY = "pickup_start_pose"  # [N, 4] x, y, z, yaw
LEVEL_KEY = "pickup_level"
# Stored state after the latest pick-up in the frame of the pick point, used to start later episodes
SNAP_VALID_KEY = "pickup_snap_valid"
SNAP_Q_KEY = "pickup_snap_q"
SNAP_QD_KEY = "pickup_snap_qd"
SNAP_ROOT_KEY = "pickup_snap_root"
SNAP_ROOT_VEL_KEY = "pickup_snap_root_vel"
SNAP_BOX_KEY = "pickup_snap_box"
SNAP_BOX_VEL_KEY = "pickup_snap_box_vel"
SNAP_HALF_KEY = "pickup_snap_half"
SNAP_MASS_KEY = "pickup_snap_mass"
# Stored state on the latest return with the box, in the frame of the start position
HSNAP_VALID_KEY = "pickup_hsnap_valid"
HSNAP_Q_KEY = "pickup_hsnap_q"
HSNAP_QD_KEY = "pickup_hsnap_qd"
HSNAP_ROOT_KEY = "pickup_hsnap_root"
HSNAP_ROOT_VEL_KEY = "pickup_hsnap_root_vel"
HSNAP_BOX_KEY = "pickup_hsnap_box"
HSNAP_BOX_VEL_KEY = "pickup_hsnap_box_vel"
HSNAP_HALF_KEY = "pickup_hsnap_half"
HSNAP_MASS_KEY = "pickup_hsnap_mass"
# Stored state at the latest lift of the box, in the frame of the rest pose of the box
LSNAP_VALID_KEY = "pickup_lsnap_valid"
LSNAP_Q_KEY = "pickup_lsnap_q"
LSNAP_QD_KEY = "pickup_lsnap_qd"
LSNAP_ROOT_KEY = "pickup_lsnap_root"
LSNAP_ROOT_VEL_KEY = "pickup_lsnap_root_vel"
LSNAP_BOX_KEY = "pickup_lsnap_box"
LSNAP_BOX_VEL_KEY = "pickup_lsnap_box_vel"
LSNAP_HALF_KEY = "pickup_lsnap_half"
LSNAP_MASS_KEY = "pickup_lsnap_mass"
LSNAP_GAP_KEY = "pickup_lsnap_gap"
LSNAP_AT_KEY = "pickup_lsnap_at"
LSNAP_TAKEN_KEY = "pickup_lsnap_taken"
SETDOWN_START_H_KEY = "pickup_setdown_start_h"
# Lift state of the running episode, which is stored only after the pick-up is complete
LPEND_VALID_KEY = "pickup_lpend_valid"
LSNAP_VALUE_KEYS = (LSNAP_Q_KEY, LSNAP_QD_KEY, LSNAP_ROOT_KEY, LSNAP_ROOT_VEL_KEY, LSNAP_BOX_KEY, LSNAP_BOX_VEL_KEY, LSNAP_GAP_KEY)
LPEND_KEYS = {key: key.replace("pickup_lsnap_", "pickup_lpend_") for key in LSNAP_VALUE_KEYS}
# Stored state on the latest arrival at the box, in the frame of the rest pose of the box
ASNAP_VALID_KEY = "pickup_asnap_valid"
ASNAP_Q_KEY = "pickup_asnap_q"
ASNAP_QD_KEY = "pickup_asnap_qd"
ASNAP_ROOT_KEY = "pickup_asnap_root"
ASNAP_ROOT_VEL_KEY = "pickup_asnap_root_vel"
ASNAP_HALF_KEY = "pickup_asnap_half"
ASNAP_MASS_KEY = "pickup_asnap_mass"
ASNAP_TAKEN_KEY = "pickup_asnap_taken"
PICK_KIND_KEY = "pickup_pick_kind"
ASNAP_MIN_STEPS = 10
PICK_KIND_NAMES = ("pick_walk", "pick_own", "pick_approach", "pick_knocked")
PICK_APPROACH = 3
PICK_KNOCKED = 4
APPROACH_DMAX_KEY, APPROACH_STREAK_KEY, APPROACH_CHECK_KEY = "pickup_approach_dmax", "pickup_approach_streak", "pickup_approach_check"
APPROACH_D_KEY = "pickup_approach_d"
HOME_BOX_KEY = "pickup_home_box"
APPROACH_CAPPED_TAG = "approach_capped"
APPROACH_BUDGET_KEY = "pickup_approach_budget"
APPROACH_SLACK = 0.10
LEVEL_BINS = 4
LEVEL_STONE_RULES = ("lift", "lift_any", "split")
SETDOWN_H_KEY, SETDOWN_STREAK_KEY, SETDOWN_CHECK_KEY = "pickup_setdown_h", "pickup_setdown_streak", "pickup_setdown_check"
SETDOWN_FLOOR_Z = 0.0
LSNAP_MIN_STEPS = 10
SETDOWN_FLOOR_TOL = 0.01
DROP_TESTS_KEY = "pickup_drop_tests"
RELEASE_READ_KEY = "pickup_release_read"
REACH_POTENTIAL_KEY = "pickup_reach_potential"
REACH_ZONE_KEY = "pickup_reach_zone"
REACH_TERMINAL_KEY = "pickup_reach_terminal"
SETDOWN_POTENTIAL_KEY = "pickup_setdown_potential"
SETDOWN_ZONE_KEY = "pickup_setdown_zone"
SETDOWN_ZONE_STEPS_KEY = "pickup_setdown_zone_steps"
SOFT_TOUCH_KEY = "pickup_soft_touch"
LAND_KEY = "pickup_landed"
TOUCHED_KEY = "pickup_log_touched"
PLACE_FOOT_KEY = "pickup_log_place_foot"
PLACE_SINCE_KEY = "pickup_log_place_since"
PLACE_FOOT_MEAN_KEY = "pickup_log_place_on_foot"
PLACE_FOOT_LOG = "pickup_place_on_foot"
PLACE_FOOT_WINDOW_S = 1.0
LOG_ONLY_STATE_KEYS = (TOUCHED_KEY, PLACE_FOOT_KEY, PLACE_SINCE_KEY, PLACE_FOOT_MEAN_KEY)
LAND_Q_KEY = "pickup_land_q"
LF_TAG = "land_factor"
SB_TASK_FORMS = ("potential", "bonus", "ladder", "valley", "valley_linger", "peak_linger", "none")
SB_PHI_KEY = "pickup_sb_phi"
SB_PAID_KEY = "pickup_sb_paid"
SB_PHI_PARTS = ("lift", "reach_lift", "reach_lift_carry", "reach_crouch_lift_carry", "reach_crouch_lift_carry_hold")
SB_STAND_PELVIS_H = 0.78
SB_CARRY_D0_KEY = "pickup_sb_carry_d0"
SB_EVENTS = 5
SB_PHASE_STEPS_KEY = "pickup_sb_phase_steps"
PADS_OFF_STEPS_KEY = "pickup_pads_off_steps"
SB_TERMINAL_KEY = "pickup_sb_terminal"
SB_ARRIVED_KEY = "pickup_sb_arrived"
SB_DECIDED_KEY = "pickup_sb_decided"
LAND_STATS = ("pickup_land_speed", "pickup_land_tilt_deg", "pickup_land_foot_gap", "pickup_land_contact", "pickup_place_foot_gap",
              "pickup_land_gentle")
GENTLE_LAND_M_S = 0.3
KEEP_CLEAR_TAG = "keep_clear"
KEEP_CLEAR_KEY = "pickup_keep_clear"
DROPS_KEY = "pickup_drops"
DOWN_KEY = "pickup_down"
DOWN_STEPS_KEY = "pickup_down_steps"
DROP_EVENT_KEY = "pickup_drop_event"
REPICK_EVENT_KEY = "pickup_repick_event"
REACH_FROZEN_KEY = "pickup_reach_frozen"
SETDOWN_FROZEN_KEY = "pickup_setdown_frozen"
DROP_SETTLE_STEPS = 50
KNOCK_STEPS_KEY = "pickup_knock_steps"
KNOCKS_KEY = "pickup_knocks"
KNOCK_EVENT_KEY = "pickup_knock_event"
REARMS_KEY = "pickup_rearms"
REARM_EVENT_KEY = "pickup_rearm_event"
REARM_ONCE = ("pk_reach", "pk_contact", "pk_press")
ONCE_LAST_KEYS = {name: name.replace("pk_", "pickup_once_last_") for name in REARM_ONCE}
KNOCK_RATE_KEYS = ("pickup_rate_knocks_spawn", "pickup_rate_rearms_spawn", "pickup_rate_rearm_lift_spawn", "pickup_rate_rearm_placed_spawn")
PSG_STEPS_KEY = "pickup_psg_steps"
PSG_OPEN_KEY = "pickup_psg_open"
PSG_HOME_STEPS_KEY = "pickup_psg_home_steps"
PSG_STATS = ("pickup_place_stand_time", "pickup_place_stand_time_spawn", "pickup_place_before_stand")
PSG_CONTACT_M = 0.02
GOAL_KEY = "command_goal_position"
BOX_PUSH_EVENT_KEY = "pickup_box_push_event"
BOX_PUSHES_KEY = "pickup_box_pushes"
BOX_PUSH_DV_KEY = "pickup_box_push_dv"  # m/s, world frame
BOX_PUSH_SALT = 0xB0C5
GRIP_PUSH_LEFT_KEY = "pickup_grip_push_left"
GRIP_PUSH_FORCE_KEY = "pickup_grip_push_force"  # world frame
GRIP_PUSH_POINT_KEY = "pickup_grip_push_point"  # box frame, from the center of the box
GRIP_PUSH_TARGET_KEY = "pickup_grip_push_target"  # index into GRIP_TARGETS
GRIP_PUSHES_KEY = "pickup_grip_pushes"
GRIP_PUSH_SALT = 0x6219
GRIP_TARGETS = ("box", "left_hand", "right_hand", "left_forearm", "right_forearm")
GRIP_PUSH_RANGES = ("grip_push_duration_s", "grip_push_box_force", "grip_push_limb_force")
BOX_SOFT_END = (0.05, 0.05, 0.09)  # solref time constant, solimp dmin, solimp width
# Pairs of softness and give per side (m)
BOX_SOFT_GIVE_TABLE = ((0, 0.0007), (0.05, 0.0013), (0.1, 0.0022), (0.15, 0.0033), (0.2, 0.0046), (0.25, 0.0063), (0.3, 0.0083), (0.35, 0.0106), (0.4, 0.013), (0.45, 0.0156), (0.5, 0.0183), (0.55, 0.021), (0.6, 0.0238), (0.65, 0.0266), (0.7, 0.0296), (0.75, 0.0326), (0.8, 0.0357), (0.85, 0.0388), (0.9, 0.0419), (0.95, 0.0451), (1, 0.0484))
# Pairs of solref time constant (s) and give per side (m)
BOX_SOFT_TC_TABLE = ((0.02, 0.0007), (0.03, 0.0013), (0.05, 0.002), (0.07, 0.0027), (0.1, 0.0051), (0.13, 0.0086), (0.16, 0.013),
                     (0.2, 0.0203), (0.23, 0.0235), (0.26, 0.0274))
BOX_SOFT_MODES = ("impedance", "timeconst")
HELD_HEIGHT_KEY = "pickup_held_height"
PLACE_PAY_KEY = "pickup_place_pay"
GAIT_MATCH_KEY = "pickup_gait_match"
PROGRESS_WALK_KEY = "pickup_progress_walk"
GAIT_MATCHED_TAG = "gait_matched"
GQ_LEGS = ("both", "out", "home")
TOLD_WALK_M_S = 0.1
ATD_CONTACT_KEY = "pickup_atd_contact"
ATD_AIR_KEY = "pickup_atd_air"
ATD_LAST_KEY = "pickup_atd_last"  # 0 left, 1 right, -1 none
ATD_PAY_KEY = "pickup_atd_pay"
ATD_PARTS_KEY = "pickup_atd_parts"
ATD_LEGS_KEY = "pickup_atd_legs"
AS_STANCE_KEY = "pickup_as_stance"  # 0 left, 1 right, -1 none
AS_AGE_KEY = "pickup_as_age"
AS_CHANGED_KEY = "pickup_as_changed"
AS_LEGS_KEY = "pickup_as_legs"
AS_LAST_D_KEY = "pickup_as_last_d"
AS_AGE_CAP = 100.0
ARM_MATCHED_TAG = "arm_matched"
CARRY_HOLD_TAG = "carry_hold"
BOX_CAPPED_TAG = "box_capped"
STAGE_TAG = "sf_stage"
SF_PICK_TAG = "sf_pick"
SF_FORMS = ("", "binary", "hold")
SF_WALK_RULES = ("box", "s4n3")
PG_TAG = "penalty_general"
UF_TAG = "upright_factor_walk"
WO_TAG = "walk_only"
RF_MATCH_KEY = "pickup_rf_match"
ONCE_SHORT = ("reach", "contact", "press", "lift", "unload")
ONCE_KEYS = {f"pk_{short}": f"pickup_once_best_{short}" for short in ONCE_SHORT}
UNLOAD_U_KEY = "pickup_unload_u"
UNLOAD_EMA_KEY = "pickup_unload_ema"
UNLOAD_TERM = "pk_unload"
UNLOAD_TAU_S = 0.1
APPROACH_LOG_BAND = (0.5, 2.0)  # m from the stand ring
AF_TAG = "arrival_factor_pick"
AF_SUM_V_KEY, AF_SUM_T_KEY, AF_COUNT_KEY, AF_FACTOR_KEY = "pickup_af_sum_v", "pickup_af_sum_t", "pickup_af_count", "pickup_af_factor"
AF_EXCESS_FORMS = ("mean", "over")
PICK_STAND_COUNT_KEY, PICK_STAND_GATE_KEY = "pickup_stand_count", "pickup_stand_gate"
PICK_STAND_COUNT_START = 1.0e4
PICK_WINDOW_KEY = "pickup_window_steps"
PICK_WINDOW_LOG_UNIT = 50.0  # time steps
AAG_SUM_KEY, AAG_COUNT_KEY = "pickup_aag_sum", "pickup_aag_count"
CARRY_RISE, CARRY_SHIFT = 0.3, 0.5
PROGRESS_DT = 0.02
SQUAT_DMIN_KEY, SQUAT_STREAK_KEY, SQUAT_CHECK_KEY = "pickup_squat_dmin", "pickup_squat_streak", "pickup_squat_check"
WB_LEVEL_KEY, WB_STREAK_KEY, WB_CHECK_KEY = "pickup_wb_level", "pickup_wb_streak", "pickup_wb_check"
RATE_KEYS = ("pickup_rate_picked", "pickup_rate_placed", "pickup_rate_dropped")
RATE_EPISODES = 1000.0


def lifted_once(internal_state: Mapping[str, Any]) -> jax.Array:
    picked = internal_state[PICKED_KEY]
    if DROPS_KEY in internal_state:
        picked = picked | (internal_state[DROPS_KEY] > 0)
    return picked


LEVEL_FAIL_TERMS: Tuple[str, ...] = ("pick_timeout", "pk_dropped", "pk_knocked", "unplaced_timeout", "pk_box_lost")


def level_fail_lookup(term_names: Sequence[str], is_timeout: Sequence[bool]) -> Tuple[bool, ...]:
    """Return per end cause code (0 = none, 1 + i = term i) whether it is a box failure."""
    return (False, *(not t and str(n) in LEVEL_FAIL_TERMS for n, t in zip(term_names, is_timeout)))


STATE_KEYS = (PICKED_KEY, PICK_COUNT_KEY, PLACED_KEY, PLACE_COUNT_KEY, REST_KEY, HALF_KEY, MASS_KEY, TARGET_KEY, SUPPORT_KEY,
              START_KEY, HELPER_T_KEY, PICK_STEP_KEY, DROPPED_KEY, RISE_TOP_KEY, START_POSE_KEY)
START_TYPES = ("spawn", "carry", "pick", "rise", "place", "squat", "squat_rise", "walk", "carry_own", "setdown")
SPAWN, CARRY, PICK, RISE, PLACE, SQUAT, SQUAT_RISE, WALK, CARRY_OWN, SETDOWN = range(10)


def start_names(p: "PickupParams") -> Tuple[str, ...]:
    return START_TYPES if p.setdown_from_lift > 0.0 else START_TYPES[:SETDOWN]


# Left arm angles per box half width (m), hand pads 4 mm (GRASP) or 20 mm (PREGRASP) off the box
GRASP_HW = (0.184, 0.1955, 0.207, 0.2185, 0.23, 0.2415, 0.253, 0.2645, 0.276)
GRASP_Q = (
    (-0.447, 0.927, -0.964, 0.095, -1.125, -0.232, 0.758), (-0.508, 1.012, -1.07, 0.092, -1.24, -0.265, 0.727),
    (-0.565, 1.086, -1.174, 0.095, -1.335, -0.306, 0.677), (-0.6, 1.144, -1.249, 0.107, -1.396, -0.347, 0.611),
    (-0.613, 1.19, -1.292, 0.126, -1.433, -0.381, 0.534), (-0.611, 1.23, -1.309, 0.152, -1.46, -0.397, 0.45),
    (-0.597, 1.267, -1.29, 0.181, -1.483, -0.377, 0.355), (-0.568, 1.302, -1.216, 0.211, -1.51, -0.283, 0.244),
    (-0.536, 1.326, -1.102, 0.255, -1.538, -0.125, 0.125),
)
PREGRASP_HW = GRASP_HW
PREGRASP_Q = (
    (-0.216, 0.699, -0.466, 0.146, -0.783, -0.055, 0.537), (-0.237, 0.779, -0.512, 0.153, -0.879, -0.053, 0.53),
    (-0.268, 0.866, -0.572, 0.162, -0.986, -0.049, 0.521), (-0.315, 0.96, -0.657, 0.173, -1.109, -0.044, 0.506),
    (-0.386, 1.059, -0.774, 0.189, -1.248, -0.039, 0.48), (-0.466, 1.149, -0.904, 0.211, -1.377, -0.038, 0.427),
    (-0.516, 1.21, -0.984, 0.243, -1.456, -0.034, 0.348), (-0.533, 1.25, -1.014, 0.285, -1.496, -0.024, 0.255),
    (-0.536, 1.279, -1.02, 0.336, -1.518, -0.011, 0.155),
)
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
MIRROR = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
PREGRASP_MEDIUM = PREGRASP_Q[4]
# The same tables for a scene in which the whole robot body can collide with the box
GRASP_HW_FULL = (
    0.023, 0.0345, 0.046, 0.0575, 0.069, 0.0805, 0.092, 0.09775, 0.1035, 0.115, 0.12075, 0.1265, 0.138,
    0.1495, 0.161, 0.1725, 0.184, 0.1955, 0.207, 0.2185, 0.23, 0.2415, 0.253, 0.2645, 0.276, 0.2875,
    0.299, 0.3105, 0.322, 0.3335, 0.345, 0.3565, 0.368, 0.3795, 0.391, 0.4025, 0.414, 0.4255, 0.437,
)
GRASP_Q_FULL = (
    (-0.35, 0.457, -1.213, 0.049, -0.385, -0.387, 1.257), (-0.361, 0.512, -1.24, 0.047, -0.398, -0.444, 1.268),
    (-0.348, 0.56, -1.235, 0.034, -0.407, -0.479, 1.251), (-0.35, 0.618, -1.248, 0.011, -0.441, -0.507, 1.243),
    (-0.355, 0.671, -1.268, 0.005, -0.465, -0.553, 1.239), (-0.357, 0.717, -1.286, 0.014, -0.477, -0.611, 1.233),
    (-0.133, 0.828, -1.191, -0.251, -0.41, -0.48, 1.229), (-0.059, 0.834, -1.121, -0.281, -0.398, -0.458, 1.187),
    (0.016, 0.833, -1.052, -0.312, -0.387, -0.433, 1.15), (0.277, 0.701, -0.75, -0.383, -0.314, -0.299, 0.938),
    (0.42, 0.54, -0.558, -0.415, -0.233, -0.213, 0.755), (0.54, 0.306, -0.364, -0.438, -0.113, -0.143, 0.514),
    (0.62, 0.014, -0.15, -0.448, 0.024, -0.121, 0.212), (0.62, -0.03, -0.062, -0.449, 0.013, -0.118, 0.113),
    (0.611, -0.012, -0.01, -0.444, -0.029, -0.115, 0.077), (0.601, 0.016, 0.036, -0.435, -0.075, -0.112, 0.049),
    (0.59, 0.044, 0.082, -0.423, -0.12, -0.109, 0.021), (0.579, 0.067, 0.131, -0.408, -0.161, -0.104, -0.012),
    (0.568, 0.099, 0.171, -0.387, -0.206, -0.104, -0.036), (0.555, 0.126, 0.215, -0.364, -0.246, -0.102, -0.066),
    (0.542, 0.152, 0.257, -0.338, -0.284, -0.099, -0.097), (0.528, 0.179, 0.299, -0.307, -0.319, -0.096, -0.13),
    (0.513, 0.205, 0.339, -0.274, -0.351, -0.093, -0.163), (0.497, 0.231, 0.379, -0.238, -0.38, -0.089, -0.198),
    (0.48, 0.256, 0.417, -0.198, -0.406, -0.085, -0.233), (0.461, 0.282, 0.455, -0.155, -0.428, -0.081, -0.27),
    (0.441, 0.308, 0.491, -0.108, -0.447, -0.077, -0.308), (0.419, 0.335, 0.526, -0.058, -0.462, -0.073, -0.348),
    (0.395, 0.362, 0.561, -0.004, -0.474, -0.07, -0.388), (0.37, 0.39, 0.593, 0.055, -0.482, -0.068, -0.429),
    (0.343, 0.42, 0.625, 0.118, -0.486, -0.067, -0.472), (0.314, 0.451, 0.655, 0.187, -0.486, -0.068, -0.515),
    (0.283, 0.484, 0.684, 0.261, -0.482, -0.072, -0.56), (0.249, 0.519, 0.712, 0.343, -0.473, -0.078, -0.607),
    (0.212, 0.557, 0.739, 0.432, -0.459, -0.088, -0.654), (0.17, 0.599, 0.766, 0.532, -0.439, -0.103, -0.704),
    (0.117, 0.644, 0.791, 0.665, -0.42, -0.147, -0.762), (0.048, 0.699, 0.82, 0.833, -0.394, -0.213, -0.828),
    (-0.041, 0.771, 0.862, 1.047, -0.337, -0.295, -0.902),
)
PREGRASP_Q_FULL = (
    (-0.097, 0.297, -0.817, -0.057, -0.25, -0.122, 0.99), (-0.084, 0.35, -0.807, -0.086, -0.281, -0.137, 0.978),
    (-0.046, 0.389, -0.775, -0.124, -0.294, -0.138, 0.944), (-0.03, 0.438, -0.757, -0.146, -0.327, -0.152, 0.924),
    (-0.02, 0.489, -0.744, -0.161, -0.365, -0.171, 0.907), (-0.01, 0.54, -0.73, -0.172, -0.405, -0.191, 0.889),
    (0.001, 0.59, -0.715, -0.181, -0.447, -0.211, 0.868), (0.319, 0.519, -0.584, -0.37, -0.256, -0.176, 0.78),
    (0.41, 0.416, -0.47, -0.395, -0.192, -0.141, 0.655), (0.567, 0.07, -0.208, -0.432, 0.005, -0.099, 0.294),
    (0.582, 0.01, -0.145, -0.434, 0.025, -0.1, 0.21), (0.581, 0.013, -0.116, -0.434, 0.007, -0.1, 0.186),
    (0.576, 0.04, -0.071, -0.431, -0.039, -0.1, 0.158), (0.57, 0.075, -0.03, -0.424, -0.089, -0.101, 0.137),
    (0.564, 0.094, 0.02, -0.414, -0.129, -0.1, 0.1), (0.556, 0.115, 0.067, -0.401, -0.169, -0.098, 0.065),
    (0.549, 0.146, 0.108, -0.382, -0.214, -0.1, 0.039), (0.539, 0.166, 0.156, -0.362, -0.251, -0.097, 0.002),
    (0.53, 0.196, 0.194, -0.337, -0.292, -0.099, -0.026), (0.519, 0.22, 0.236, -0.309, -0.327, -0.097, -0.061),
    (0.507, 0.243, 0.278, -0.278, -0.36, -0.095, -0.096), (0.492, 0.259, 0.324, -0.246, -0.384, -0.087, -0.14),
    (0.478, 0.289, 0.358, -0.207, -0.416, -0.088, -0.171), (0.459, 0.303, 0.405, -0.168, -0.432, -0.078, -0.218),
    (0.444, 0.334, 0.435, -0.122, -0.458, -0.079, -0.251), (0.423, 0.357, 0.472, -0.074, -0.474, -0.075, -0.293),
    (0.402, 0.381, 0.508, -0.023, -0.487, -0.07, -0.335), (0.378, 0.406, 0.543, 0.033, -0.495, -0.067, -0.379),
    (0.352, 0.432, 0.576, 0.093, -0.5, -0.065, -0.423), (0.324, 0.459, 0.609, 0.158, -0.501, -0.064, -0.469),
    (0.294, 0.489, 0.64, 0.229, -0.497, -0.065, -0.515), (0.261, 0.52, 0.67, 0.306, -0.49, -0.069, -0.563),
    (0.225, 0.554, 0.699, 0.39, -0.477, -0.077, -0.612), (0.185, 0.591, 0.727, 0.484, -0.458, -0.088, -0.663),
    (0.14, 0.633, 0.755, 0.59, -0.432, -0.105, -0.716), (0.088, 0.68, 0.783, 0.712, -0.396, -0.129, -0.771),
    (0.027, 0.737, 0.813, 0.855, -0.345, -0.162, -0.827), (-0.046, 0.81, 0.842, 1.03, -0.272, -0.205, -0.882),
    (-0.154, 0.922, 0.867, 1.297, -0.176, -0.295, -0.936),
)


def arm_angles(q_left: Tuple[float, ...]) -> Dict[str, float]:
    left = {f"left_{joint}_joint": float(v) for joint, v in zip(ARM_JOINTS, q_left)}
    right = {f"right_{joint}_joint": float(v * s) for joint, v, s in zip(ARM_JOINTS, q_left, MIRROR)}
    return {**left, **right}


def is_pickup(config: Any) -> bool:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    return term is not None and bool((term.params or {}).get(OBJECT_PARAM))


PHYSICS_RANGES = ("hand_friction_range", "ground_friction_range", "contact_timeconst_range", "contact_dampratio_range",
                  "contact_dmin_range", "contact_dmax_range", "contact_width_range", "inertia_scale_range")
PHYSICS_COLUMNS = ("hand_friction", "ground_friction", "hand_timeconst", "hand_dampratio", "hand_dmin", "hand_dmax", "hand_width",
                   "ground_timeconst", "ground_dampratio", "ground_dmin", "ground_dmax", "ground_width", "com_x", "com_y", "com_z",
                   "inertia_scale")


@dataclasses.dataclass(frozen=True)
class PickupParams:
    torso: str = "torso_link"
    pick_standoff: float = 0.115  # m behind the box's back face
    place_distance: float = 0.40  # m beyond the start position, along the return heading
    carry_back: float = 0.12  # back face of the box in front of the torso origin (torso frame x)
    carry_bottom: float = -0.05  # bottom of the box above the torso origin (torso frame z)
    size_scale_range: Tuple[float, float] | None = (0.8, 1.2)
    size_scale_axes: Tuple[float, ...] | None = None
    size_axes_level: bool = False
    size_common_share: float = 0.0
    size_common_corners: float = 0.0
    size_scale_range_start: Tuple[float, float] | None = None
    mass_min: float = 0.5
    mass_max: float = 3.0
    box_physics: bool = False
    hand_friction_range: Tuple[float, float] = (0.5, 1.2)
    ground_friction_range: Tuple[float, float] = (0.3, 1.0)
    contact_timeconst_range: Tuple[float, float] = (0.01, 0.03)
    contact_dampratio_range: Tuple[float, float] = (0.8, 1.2)
    contact_dmin_range: Tuple[float, float] = (0.85, 0.95)
    contact_dmax_range: Tuple[float, float] = (0.95, 0.99)
    contact_width_range: Tuple[float, float] = (0.001, 0.005)
    com_offset_share: float = 0.25
    inertia_scale_range: Tuple[float, float] = (0.7, 1.4)
    box_soft_share: float = 0.0
    box_soft_give_range: Tuple[float, float] = (0.0, 0.025)
    box_soft_mode: str = "impedance"
    mass_full_range: bool = False
    mass_per_friction: float = 4.0
    level_scale: float = 1.0
    level_source: str = "difficulty"
    level_up: float = 0.01
    level_down: float = 0.02
    gait_runs_before_pick: bool = False
    level_counts_spawn: bool = True
    level_counts_reached: bool = False
    level_init: float = 0.0
    lift_height: float = 0.05
    lift_steps: int = 25
    face_tol: float = 0.01
    pad_overlap_share: float = 0.0
    pick_tilt: float = 0.52
    drop_touch: float = 0.02
    drop_distance: float = 0.25
    drop_tilt: float = 0.785
    pick_tilt_test: bool = True
    drop_tilt_test: bool = True
    drop_pads_off_s: float = 0.0
    tilt_any_face: bool = False
    drop_free_gap: float = 0.0
    once_pay_s: float = 0.0
    once_terms: str = "reach,contact,press,lift"
    once_pay_grip: bool = False
    rush_gates_full: bool = False
    drop_exempt_over_target: bool = False
    release_height_max: float = 0.04
    release_graded: bool = False
    release_full_height: float = 0.04
    release_low_pay: float = 0.5
    gait_matched_box_pay: bool = False
    gait_match_tau: float = 0.5
    gait_match_full: float = 0.9
    gait_match_zero: float = 0.6
    gait_match_carry_only: bool = False
    arm_matched_walk_pay: bool = False
    arm_match_sigma2: float = 0.5
    level_success_home: bool = False
    sb_level_rule: str = "box_home"
    approach_speed_cap: float = 0.0
    walk_out_boost: float = 1.0
    walk_out_ar_tau: float = 0.0
    gait_quality: bool = False
    gq_floor: float = 0.4
    gq_speed_lo: float = 0.75
    gq_speed_hi: float = 1.15
    gq_speed_slack: float = 0.05
    gq_speed_sigma: float = 0.25
    gq_flight_h0: float = 0.02
    gq_flight_sigma: float = 0.03
    gq_rhythm_floor: float = 0.5
    gq_clear_share: float = 0.8
    gq_clear_sigma: float = 0.04
    gq_tilt_ok_deg: float = 10.0
    gq_tilt_sigma_deg: float = 15.0
    gq_legs: str = "both"
    gait_score: bool = False
    gs_floor: float = 0.3
    gs_prior_steps: float = 25.0
    walk_out_boost_ramp: bool = False
    wb_ramp_threshold: float = 0.5
    wb_ramp_streak: int = 3
    wb_ramp_step: float = 0.25
    wb_ramp_check_steps: int = 128
    alt_touchdown: bool = False
    atd_contact_m: float = 0.02
    atd_swing_s: float = 0.4
    alt_step: bool = False
    alt_step_window_s: float = 0.75
    alt_step_contact_m: float = 0.02
    atd_lift_m: float = 0.0
    knock_shift: float = 0.15
    knock_tilt: float = 0.52
    place_height_tol: float = 0.02
    place_speed: float = 0.05
    place_tilt: float = 0.26
    place_xy: float = 0.15
    place_zone: float = 0.0
    release_distance: float = 0.03
    release_test: str = "clearance"
    place_steps: int = 25
    place_contact_free: bool = False
    place_contact_gap: float = 0.005
    pad_x: float = 0.04
    pad_x_from_back: float = 0.0
    reach_shaping: bool = False
    reach_shaping_crouch: float = 0.55
    reach_shaping_k: float = 1.0
    setdown_shaping: bool = False
    setdown_k: float = 1.0
    setdown_crouch: float = 0.55
    setdown_start_share: float = 0.0
    home_fade_steps: int = 0
    stand_over_target: bool = False
    stand_back: float = 0.0
    soft_landing_sigma: float = 0.0
    land_factor_sigma: float = 0.0
    land_factor_floor: float = 0.25
    soft_landing_touch: float = 0.01
    keep_clear_m: float = 0.0
    keep_clear_sigma: float = 0.05
    keep_clear_floor: float = 0.3
    keep_clear_shift: float = 0.08
    squat_curriculum: bool = False
    squat_curriculum_threshold: float = 0.5
    squat_curriculum_streak: int = 3
    squat_curriculum_step: float = 0.1
    squat_curriculum_check_steps: int = 128
    squat_dmin_init: float = 1.0
    command_after_starts: bool = False
    stage_plateau: bool = False
    reach_radius: float = 1.0
    pick_start_probability: float = 0.3
    rise_start_probability: float = 0.2
    place_start_probability: float = 0.1
    carry_start_probability: float = 0.2
    carry_start_turned: float = 0.0
    carry_start_partial: float = 0.0
    carry_turn_adaptive: bool = False
    squat_start_probability: float = 0.0
    squat_rise_probability: float = 0.0
    walk_start_probability: float = 0.0
    start_fade_level: float = 0.0
    place_from_home: float = 0.0
    pick_from_arrival: float = 0.0
    pick_walk_share: float = 0.0
    pick_walk_standoff: Tuple[float, float] = (0.3, 0.8)
    knocked_pick_share: float = 0.0
    knocked_shift_range: Tuple[float, float] = (0.05, 0.25)
    knocked_turn_range: Tuple[float, float] = (15.0, 80.0)  # deg
    knocked_clear: float = 0.0
    knocked_edge_margin: float = 0.05
    approach_start_probability: float = 0.0
    approach_d_min: float = 0.35
    approach_face_gap: float = 0.15
    approach_d_init: float = 0.38
    approach_d_step: float = 0.25
    approach_d_cap: float = 15.0
    approach_platform_margin: float = 0.2
    approach_curriculum_threshold: float = 0.5
    approach_curriculum_streak: int = 3
    approach_curriculum_check_steps: int = 4096
    setdown_from_lift: float = 0.0
    setdown_curriculum: bool = False
    setdown_h_start: float = 0.05
    setdown_h_max: float = 0.70
    setdown_h_step: float = 0.05
    setdown_curriculum_threshold: float = 0.5
    setdown_curriculum_streak: int = 3
    setdown_curriculum_check_steps: int = 128
    setdown_snapshot_xy: float = 0.10
    setdown_snapshot_max_tilt: float = 0.0
    setdown_grip: bool = False
    setdown_grip_h: float = 0.02
    drop_repick: bool = False
    place_stand_gate: bool = False
    place_stand_speed: float = 0.1
    place_stand_s: float = 0.3
    knock_rearm: bool = False
    knock_shift_m: float = 0.05
    knock_turn_deg: float = 10.0
    knock_gap_m: float = 0.02
    knock_speed: float = 0.05
    knock_rest_s: float = 0.5
    knock_floor_m: float = 0.03
    knock_rearm_max: int = 2
    carry_from_pick: float = 0.0
    walk_start_grasp: str = "human"
    starts_in_eval: bool = False
    box_obs_clip: float = 0.0
    spawn_partial: float = 0.0
    spawn_partial_range: Tuple[float, float] = (0.0, 0.9)
    spawn_standing: bool = False
    spawn_min_share: float = 0.0
    squat_min_share: float = 0.0
    lift_find_squat: float = 0.0
    lift_find_pick: float = 0.0
    lift_find_target: float = 0.5
    place_max_share: float = 0.0
    # Draw the start types by their learning progress (lp)
    start_lp: bool = False
    start_lp_mode: str = "progress"
    start_lp_band: bool = False
    start_lp_band_floor: float = 0.25
    start_lp_min_home: float = 0.2
    start_lp_floor: float = 0.02
    start_lp_floor_base: float = 0.0
    start_lp_tau_fast: float = 200.0
    start_lp_tau_slow: float = 2000.0
    start_lp_base_weight: float = 0.01
    pick_after_wait: bool = False
    stone_rule_in_arena: bool = False
    return_needs_way_out: bool = False
    carry_any_level: bool = False
    rise_height: float = 0.08
    rise_steps: int = 50
    rise_hold_steps: int = 50
    rise_fade_steps: int = 100
    rise_stiffness: float = 300.0
    rise_damping: float = 35.0
    rise_rot_stiffness: float = 100.0
    rise_rot_damping: float = 20.0
    hold_steps: int = 50
    hold_fade_steps: int = 50
    hold_stiffness: float = 100.0
    hold_damping: float = 20.0
    time_neutral: bool = False
    tn_slack: float = 0.9
    tn_rate: float = 1.0
    tn_speed: float = 0.0
    tn_depart_radius: float = 0.3
    tn_legs: str = "both"
    # One reward term that pays the lift, the lowering and the release of the box
    sb_task: str = ""
    sb_c: float = 0.0
    sb_bonus: float = 0.0
    sb_success: float = 0.0
    sb_valley_k: float = 0.0
    sb_peak: float = 0.0
    sb_linger_s: float = 6.0
    sb_pick_radius: float = 0.5
    sb_stand_s: float = 1.0
    sb_lower_h: float = 0.5
    sb_gamma: float = 0.99
    sb_phi_parts: str = "lift"
    sb_reach_d: float = 0.6
    sb_pay_latches: bool = False
    sb_carry_route: bool = False
    sb_zone_r: float = 0.0
    sb_zone_from: str = "center"
    carry_hold_sigma: float = 0.0
    box_pay_cap: float = 0.0
    penalty_factor_p0: float = 0.0
    # After the waiting time the stage factor lowers the rewards tagged sf_stage until the pick-up
    sf_form: str = ""
    sf_low: float = 0.25
    sf_hold_sigma: float = 0.15
    sf_walk_rule: str = "box"
    posture_general: bool = False
    # The upright factor scales the rewards tagged upright_factor_walk by the torso tilt and the arm pose
    upright_factor_tilt_sigma2: float = 0.0
    upright_factor_arm_scale: float = 0.0
    upright_factor_pelvis_sigma2: float = 0.0
    upright_factor_tilt_band: float = 0.0
    upright_factor_no_arm: bool = False
    upright_factor_floor: float = 0.0
    walk_only: bool = False
    # The rhythm factor scales the rewards tagged upright_factor_walk by how well the feet match the gait clock
    rf_full: float = 0.0
    rf_zero: float = 0.70
    rf_floor: float = 0.3
    rf_tau: float = 1.0
    rf_legs: str = "both"
    approach_log: bool = False
    arrival_factor: bool = False
    arrival_factor_margin: float = 0.15
    arrival_factor_sigma2: float = 0.1
    arrival_factor_mode: str = "episode"
    arrival_factor_band_far: float = 2.0
    arrival_factor_band_near: float = 0.5
    arrival_factor_step_sigma2: float = 0.0
    arrival_factor_excess: str = "mean"
    pick_stand_s: float = 0.0
    pick_window: Tuple[float, float] | None = None
    pick_window_speed: float = 0.7
    pick_window_max_s: float = 20.0
    arrival_factor_ends_at_lift: bool = False
    # These gates lower the pick-up rewards for a rush to the box: speed (fz), arm pose (aag),
    # step rate (srg, srgr, rrg), step length (slg), swing time (swg) and gait clock (cmg)
    fz_sigma2: float = 0.0
    fz_far: float = 0.75
    aag_sigma: float = 0.0
    aag_ok: float = 0.5
    aag_scale: str = "penalty"
    pick_price_scale: str = ""
    arm_walk_to_ring: bool = False
    arms_band: str = ""
    arms_band_m: float = 1.2
    srg_rate: float = 0.0
    srg_sigma: float = 0.5
    srg_min_s: float = 0.5
    srg_floor: float = 0.0
    slg_len: float = 0.0
    slg_sigma: float = 0.08
    swg_s: float = 0.0
    swg_sigma: float = 0.1
    rrg_ratio: float = 0.0
    rrg_sigma: float = 0.3
    rrg_floor: float = 0.5
    rrg_far: float = 4.5
    rrg_min_far_s: float = 1.0
    # The walk-out boost raises the rewards tagged upright_factor_walk on the way to the box
    wo_boost: float = 1.0
    wo_boost_told: float = 0.1
    srgr_rate: float = 0.0
    srgr_sigma: float = 0.5
    srgr_swing_s: float = 0.1
    srgr_apex_m: float = 0.04
    cmg_sigma: float = 0.0
    cmg_floor: float = 0.5
    walk_to_ring: bool = False
    walk_to_ring_arms_at_reach: bool = False
    stand_tol_m: float = 0.0
    box_push_interval_s: float = 0.0
    box_push_max: float = 0.0
    box_push_held_only: bool = True
    box_push_in_eval: bool = False
    grip_push_interval_s: float = 0.0
    grip_push_duration_s: Tuple[float, float] = (0.1, 1.0)
    grip_push_box_force: Tuple[float, float] = (0.0, 35.0)
    grip_push_limb_force: Tuple[float, float] = (0.0, 15.0)
    grip_push_limb_share: float = 0.3
    grip_push_down_share: float = 0.5
    grip_push_down_cone_deg: float = 45.0
    grip_push_in_eval: bool = False
    fit_mats: bool = False
    home_snap: str = "legacy"
    sf_task: bool = False
    sf_pick_floor: float = 0.3
    sf_place_floor: float = 0.5
    place_home_mat: bool = False
    place_rest_kernel: bool = False
    home_hold_pay: bool = False
    draw_level_source: str = ""
    draw_level_full_at: float = 0.0
    centre_half: Tuple[float, float, float] | None = None
    any_hold_latch: bool = False
    home_backward: bool = False
    box_set: str = ""
    box_set_scale: float = 0.1
    box_set_mass: str = "set"
    mass_bound_init: float = 1.8
    mass_bound_range: Tuple[float, float] = (1.0, 5.5)
    mass_bound_step: float = 1.1
    mass_bound_hold_s: float = 2.0
    mass_bound_up: str = "hold"
    mass_bound_rise: float = 0.3
    mass_bound_shift: float = 0.5
    mass_bound_stand: float = 0.6
    box_set_carry_back: float = 0.20
    box_set_small_share: float = 0.0
    set_small_squat_starts: bool = False
    box_view_log: bool = False
    box_view_worlds: int = 64
    box_view_every: int = 5
    box_view_stones: bool = False

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> "PickupParams":
        params = legacy_stool.stool_params_without_stool(params)
        kinds = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(params) - set(kinds)
        if unknown:
            raise ValueError(f"pickup: unknown params {sorted(unknown)}")
        out = {}
        for name, value in params.items():
            if name in ("size_scale_range", "size_scale_range_start"):
                out[name] = None if value is None else tuple(float(v) for v in value)
            elif name == "size_scale_axes":
                axes = None if value is None else tuple(float(v) for v in value)
                if axes is not None and (len(axes) != 6 or not all(0.0 < axes[2 * i] <= axes[2 * i + 1] for i in range(3))):
                    raise ValueError(f"pickup: size_scale_axes must be (lo_x, hi_x, lo_y, hi_y, lo_z, hi_z) with 0 < lo <= hi, not {value!r}")
                out[name] = axes
            elif name == "centre_half":
                centre = None if value is None else tuple(float(v) for v in value)
                if centre is not None and (len(centre) != 3 or not all(v > 0.0 for v in centre)):
                    raise ValueError(f"pickup: centre_half must be None or (hx, hy, hz) with every half size > 0 (m), not {value!r}")
                out[name] = centre
            elif name == "box_soft_give_range":
                lo, hi = (float(v) for v in value)
                top = BOX_SOFT_GIVE_TABLE[-1][1]
                if not 0.0 <= lo <= hi <= top:
                    raise ValueError(f"pickup: box_soft_give_range must be [low, high] m with 0 <= low <= high <= {top} (the soft end's give), not {value!r}")
                out[name] = (lo, hi)
            elif name in GRIP_PUSH_RANGES:
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi or (name == "grip_push_duration_s" and lo <= 0.0):
                    raise ValueError(f"pickup: {name} must be [low, high] with 0 <= low <= high (the time's low > 0), not {value!r}")
                out[name] = (lo, hi)
            elif name in PHYSICS_RANGES:
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi:
                    raise ValueError(f"pickup: {name} must be [low, high] with 0 <= low <= high, not {value!r}")
                out[name] = (lo, hi)
            elif name == "pick_walk_standoff":
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi <= 2.0:
                    raise ValueError(f"pickup: pick_walk_standoff must be 0 <= lo <= hi <= 2 (m), not {value!r}")
                out[name] = (lo, hi)
            elif name == "pick_window":
                lo, hi = (float(v) for v in value) if value is not None else (None, None)
                if value is not None and not 0.0 < lo <= hi <= 4.0:
                    raise ValueError(f"pickup: pick_window must be None or [lo, hi] with 0 < lo <= hi <= 4, not {value!r}")
                out[name] = None if value is None else (lo, hi)
            elif name == "spawn_partial_range":
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi <= 1.0:
                    raise ValueError(f"pickup: spawn_partial_range must be 0 <= lo <= hi <= 1, not {value!r}")
                out[name] = (lo, hi)
            elif name == "knocked_shift_range":
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi <= 0.5:
                    raise ValueError(f"pickup: knocked_shift_range must be 0 <= lo <= hi <= 0.5 (m), not {value!r}")
                out[name] = (lo, hi)
            elif name == "knocked_turn_range":
                lo, hi = (float(v) for v in value)
                if not 0.0 <= lo <= hi <= 90.0:
                    raise ValueError(f"pickup: knocked_turn_range must be 0 <= lo <= hi <= 90 (deg), not {value!r}")
                out[name] = (lo, hi)
            elif name == "mass_bound_range":
                lo, hi = (float(v) for v in value)
                if not 0.0 < lo <= hi:
                    raise ValueError(f"pickup: mass_bound_range (bound) must be [low, high] kg with 0 < low <= high, not {value!r}")
                out[name] = (lo, hi)
            elif isinstance(kinds[name].default, bool):
                out[name] = bool(value)
            elif isinstance(kinds[name].default, int):
                out[name] = int(value)
            elif isinstance(kinds[name].default, float):
                out[name] = float(value)
            else:
                out[name] = value
        for name in ("size_common_share", "size_common_corners"):
            if not 0.0 <= out.get(name, 0.0) <= 1.0:
                raise ValueError(f"pickup: {name} must be in [0, 1], not {out[name]!r}")
        if not 0.0 <= out.get("com_offset_share", 0.0) < 1.0:
            raise ValueError(f"pickup: com_offset_share must be in [0, 1), not {out['com_offset_share']!r}")
        if out.get("contact_timeconst_range", cls.contact_timeconst_range)[0] <= 0.0 or out.get("inertia_scale_range", cls.inertia_scale_range)[0] <= 0.0:
            raise ValueError("pickup: contact_timeconst_range and inertia_scale_range must be positive")
        if out.get("contact_dmax_range", cls.contact_dmax_range)[1] >= 1.0 or out.get("contact_dmin_range", cls.contact_dmin_range)[0] <= 0.0:
            raise ValueError("pickup: the solimp dmin / dmax ranges must lie inside (0, 1)")
        if out.get("walk_start_grasp", "human") not in ("human", "p1"):
            raise ValueError(f"pickup: walk_start_grasp must be 'human' or 'p1', not {out['walk_start_grasp']!r}")
        if out.get("sb_task", "") not in ("", *SB_TASK_FORMS):
            raise ValueError(f"pickup: sb_task must be one of {SB_TASK_FORMS} (or empty: off), not {out['sb_task']!r}")
        if out.get("sb_level_rule", "box_home") not in ("box_home", "home", *LEVEL_STONE_RULES):
            raise ValueError(f"pickup: sb_level_rule must be 'box_home', 'home' or one of {LEVEL_STONE_RULES}, not {out['sb_level_rule']!r}")
        if (out.get("sb_level_rule", "box_home") in LEVEL_STONE_RULES and not out.get("return_needs_way_out", False)
                and not out.get("stone_rule_in_arena", False)):
            raise ValueError("pickup: the stone rules (sb_level_rule lift / lift_any / split) count home starts only: they need return_needs_way_out")
        if out.get("stand_tol_m", 0.0) < 0.0:
            raise ValueError(f"pickup: stand_tol_m must be >= 0, not {out['stand_tol_m']!r}")
        if not 0.0 <= out.get("box_soft_share", 0.0) <= 1.0:
            raise ValueError(f"pickup: box_soft_share must be in [0, 1], not {out['box_soft_share']!r}")
        if out.get("box_soft_share", 0.0) > 0.0 and not out.get("box_physics", False):
            raise ValueError("pickup: box_soft_share softens the box_physics hand contact: it needs box_physics")
        if out.get("box_soft_mode", "impedance") not in BOX_SOFT_MODES:
            raise ValueError(f"pickup: box_soft_mode must be one of {BOX_SOFT_MODES}, not {out['box_soft_mode']!r}")
        if out.get("box_soft_mode", "impedance") == "timeconst" and out.get("box_soft_give_range", (0.0, 0.025))[1] > BOX_SOFT_TC_TABLE[-1][1]:
            raise ValueError(f"pickup: box_soft_mode 'timeconst' gives at most {BOX_SOFT_TC_TABLE[-1][1]} m (BOX_SOFT_TC_TABLE), not "
                             f"{out['box_soft_give_range']!r}")
        if out.get("grip_push_interval_s", 0.0) < 0.0:
            raise ValueError(f"pickup: grip_push_interval_s must be >= 0 (0 = off), not {out['grip_push_interval_s']!r}")
        for name in ("grip_push_limb_share", "grip_push_down_share"):
            if not 0.0 <= out.get(name, 0.0) <= 1.0:
                raise ValueError(f"pickup: {name} must be in [0, 1], not {out[name]!r}")
        if not 0.0 <= out.get("grip_push_down_cone_deg", 45.0) <= 180.0:
            raise ValueError(f"pickup: grip_push_down_cone_deg must be in [0, 180], not {out['grip_push_down_cone_deg']!r}")
        if out.get("sb_zone_from", "center") not in ("center", "stand"):
            raise ValueError(f"pickup: sb_zone_from must be 'center' or 'stand', not {out['sb_zone_from']!r}")
        if out.get("sb_phi_parts", "lift") not in SB_PHI_PARTS:
            raise ValueError(f"pickup: sb_phi_parts must be one of {SB_PHI_PARTS}, not {out['sb_phi_parts']!r}")
        if out.get("sb_phi_parts", "lift") == "reach_lift" and out.get("sb_task", "") not in ("potential", "bonus"):
            raise ValueError("pickup: sb_phi_parts 'reach_lift' needs sb_task 'potential' or 'bonus'")
        if "carry" in out.get("sb_phi_parts", "lift") and out.get("sb_task", "") != "potential":
            raise ValueError(f"pickup: sb_phi_parts {out['sb_phi_parts']!r} needs sb_task 'potential'")
        if out.get("sb_pay_latches", False) and out.get("sb_task", "") not in ("potential", "bonus"):
            raise ValueError("pickup: sb_pay_latches is an option of sb_task 'potential' or 'bonus' (their one-time latch pays)")
        if out.get("sb_carry_route", False) and "carry" not in out.get("sb_phi_parts", "lift"):
            raise ValueError("pickup: sb_carry_route needs a carry part in sb_phi_parts")
        if out.get("release_test", "clearance") not in ("clearance", "face"):
            raise ValueError(f"pickup: release_test must be 'clearance' or 'face', not {out['release_test']!r}")
        pads_off = out.get("drop_pads_off_s", 0.0)
        if pads_off != 0.0 and not PROGRESS_DT <= pads_off <= 5.0:
            raise ValueError(f"pickup: drop_pads_off_s must be 0 (off) or in [{PROGRESS_DT}, 5] s, not {pads_off!r}")
        if float(out.get("drop_free_gap", 0.0) or 0.0) < 0.0 or (float(out.get("drop_free_gap", 0.0) or 0.0) > 0.0 and pads_off <= 0.0):
            raise ValueError("pickup: drop_free_gap must be >= 0 and needs drop_pads_off_s > 0")
        if not 0.0 <= float(out.get("once_pay_s", 0.0)) <= 10.0:
            raise ValueError(f"pickup: once_pay_s must be in [0, 10] s (0 = off), not {out['once_pay_s']!r}")
        once = tuple(t.strip() for t in str(out.get("once_terms", cls.once_terms)).split(",") if t.strip())
        if not once or set(once) - set(ONCE_SHORT):
            raise ValueError(f"pickup: once_terms must be a comma list of {ONCE_SHORT}, not {out.get('once_terms')!r}")
        if out.get("once_pay_grip", False) and float(out.get("once_pay_s", 0.0)) <= 0.0:
            raise ValueError("pickup: once_pay_grip (the grip pay) holds the once terms' values; it needs once_pay_s > 0")
        if out.get("size_axes_level", False) and out.get("size_scale_axes") is None:
            raise ValueError("pickup: size_axes_level puts size_scale_axes on the level; it needs size_scale_axes")
        start = out.get("size_scale_range_start")
        if start is not None:
            end = out.get("size_scale_range", cls.size_scale_range)
            if end is None:
                raise ValueError("pickup: size_scale_range_start widens size_scale_range with the level; it needs a size_scale_range")
            if len(start) != 2 or not 0.0 < start[0] <= start[1]:
                raise ValueError(f"pickup: size_scale_range_start must be [low, high] with 0 < low <= high, not {start!r}")
        share = out.get("setdown_from_lift", cls.setdown_from_lift)
        if not 0.0 <= share <= 1.0:
            raise ValueError(f"pickup: setdown_from_lift must be in [0, 1], not {share!r}")
        if out.get("setdown_curriculum", False) and share <= 0.0:
            raise ValueError("pickup: setdown_curriculum moves the SETDOWN starts' height; it needs setdown_from_lift > 0")
        h_start, h_max = out.get("setdown_h_start", cls.setdown_h_start), out.get("setdown_h_max", cls.setdown_h_max)
        if not 0.0 < h_start <= h_max:
            raise ValueError(f"pickup: the set-down heights must be 0 < setdown_h_start <= setdown_h_max, not {h_start!r}, {h_max!r}")
        if (out.get("setdown_h_step", cls.setdown_h_step) <= 0.0 or out.get("setdown_curriculum_streak", cls.setdown_curriculum_streak) < 1
                or out.get("setdown_curriculum_check_steps", cls.setdown_curriculum_check_steps) < 1):
            raise ValueError("pickup: setdown_h_step must be > 0, setdown_curriculum_streak and setdown_curriculum_check_steps >= 1")
        if out.get("keep_clear_m", 0.0) < 0.0 or out.get("keep_clear_sigma", cls.keep_clear_sigma) <= 0.0 or out.get(
                "keep_clear_shift", cls.keep_clear_shift) <= 0.0 or not 0.0 <= out.get("keep_clear_floor", cls.keep_clear_floor) <= 1.0:
            raise ValueError("pickup: keep_clear_m >= 0, keep_clear_sigma and keep_clear_shift > 0, keep_clear_floor in [0, 1]")
        if out.get("soft_landing_sigma", 0.0) < 0.0 or out.get("soft_landing_touch", cls.soft_landing_touch) <= 0.0:
            raise ValueError("pickup: soft_landing_sigma must be >= 0 and soft_landing_touch > 0")
        if out.get("land_factor_sigma", 0.0) < 0.0 or not 0.0 <= out.get("land_factor_floor", cls.land_factor_floor) <= 1.0:
            raise ValueError("pickup: land_factor_sigma must be >= 0 and land_factor_floor in [0, 1]")
        if out.get("land_factor_sigma", 0.0) > 0.0 and not out.get("place_contact_free", False):
            raise ValueError("pickup: land_factor_sigma reads the touch-down latch of place_contact_free")
        if out.get("place_home_mat", False) and not out.get("fit_mats", False):
            raise ValueError("pickup: place_home_mat places on the realism course's drawn start mat (needs fit_mats)")
        if out.get("place_home_mat", False) and out.get("sb_level_rule", "box_home") == "home":
            raise ValueError("pickup: place_home_mat is built for the corridor's box line (not sb_level_rule 'home')")
        if out.get("approach_speed_cap", 0.0) < 0.0:
            raise ValueError("pickup: approach_speed_cap must be >= 0")
        if out.get("walk_out_boost", 1.0) <= 0.0 or out.get("walk_out_ar_tau", 0.0) < 0.0:
            raise ValueError("pickup: walk_out_boost must be > 0 and walk_out_ar_tau >= 0")
        if not 0.0 <= out.get("setdown_grip_h", 0.02) <= 0.05:
            raise ValueError(f"pickup: setdown_grip_h must be in [0, 0.05] m, not {out['setdown_grip_h']!r}")
        for share in ("pick_from_arrival", "pick_walk_share", "knocked_pick_share"):
            if not 0.0 <= out.get(share, 0.0) <= 1.0:
                raise ValueError(f"pickup: {share} must be in [0, 1], not {out[share]!r}")
        if out.get("knocked_clear", cls.knocked_clear) < 0.0 or out.get("knocked_edge_margin", cls.knocked_edge_margin) < 0.0:
            raise ValueError("pickup: knocked_clear and knocked_edge_margin must be >= 0 (m)")
        if out.get("setdown_snapshot_xy", cls.setdown_snapshot_xy) <= 0.0:
            raise ValueError(f"pickup: setdown_snapshot_xy must be > 0, not {out['setdown_snapshot_xy']!r}")
        if not 0.0 <= out.get("setdown_snapshot_max_tilt", 0.0) < math.pi:
            raise ValueError(f"pickup: setdown_snapshot_max_tilt must be in [0, pi) rad (0 = off), not {out['setdown_snapshot_max_tilt']!r}")
        if out.get("setdown_snapshot_max_tilt", 0.0) > 0.0 and out.get("setdown_from_lift", cls.setdown_from_lift) <= 0.0:
            raise ValueError("pickup: setdown_snapshot_max_tilt bounds the SETDOWN starts' lift snapshot; it needs setdown_from_lift > 0")
        if out.get("carry_hold_sigma", 0.0) < 0.0 or out.get("box_pay_cap", 0.0) < 0.0:
            raise ValueError("pickup: carry_hold_sigma and box_pay_cap must be >= 0 (0 = off)")
        if out.get("penalty_factor_p0", 0.0) < 0.0:
            raise ValueError("pickup: penalty_factor_p0 must be >= 0 (0 = off)")
        if out.get("sf_form", "") not in SF_FORMS or out.get("sf_walk_rule", "box") not in SF_WALK_RULES:
            raise ValueError(f"pickup: sf_form must be one of {SF_FORMS} and sf_walk_rule one of {SF_WALK_RULES}")
        if not 0.0 <= out.get("sf_low", cls.sf_low) <= 1.0 or out.get("sf_hold_sigma", cls.sf_hold_sigma) <= 0.0:
            raise ValueError("pickup: sf_low must be in [0, 1] and sf_hold_sigma > 0")
        if out.get("upright_factor_tilt_band", 0.0) < 0.0 or ((out.get("upright_factor_tilt_band", 0.0) > 0.0 or out.get("upright_factor_no_arm", False))
                                                   and not out.get("upright_factor_tilt_sigma2", 0.0) > 0.0):
            raise ValueError("pickup: upright_factor_tilt_band must be >= 0, and upright_factor_tilt_band / upright_factor_no_arm need the upright factor (upright_factor_tilt_sigma2 > 0)")
        if out.get("upright_factor_pelvis_sigma2", 0.0) < 0.0 or (out.get("upright_factor_pelvis_sigma2", 0.0) > 0.0 and not out.get("upright_factor_tilt_sigma2", 0.0) > 0.0):
            raise ValueError("pickup: upright_factor_pelvis_sigma2 must be >= 0 and needs the upright factor (upright_factor_tilt_sigma2 > 0)")
        if out.get("rf_full", 0.0) > 0.0:
            if not out.get("upright_factor_tilt_sigma2", 0.0) > 0.0:
                raise ValueError("pickup: rf_full (the rhythm factor) scales the upright_factor_walk terms, so it needs the upright factor (upright_factor_tilt_sigma2 > 0)")
            if not (0.0 <= out.get("rf_zero", 0.70) < out["rf_full"] <= 1.0 and 0.0 <= out.get("rf_floor", 0.3) < 1.0 and out.get("rf_tau", 1.0) > 0.0):
                raise ValueError("pickup: the rhythm factor needs 0 <= rf_zero < rf_full <= 1, 0 <= rf_floor < 1 and rf_tau > 0")
        if out.get("arrival_factor_mode", "episode") not in ("episode", "step"):
            raise ValueError(f"pickup: arrival_factor_mode is 'episode' or 'step', not {out['arrival_factor_mode']!r}")
        if out.get("arrival_factor_ends_at_lift", False) and not out.get("arrival_factor", False):
            raise ValueError("pickup: arrival_factor_ends_at_lift is an option of the arrival factor (needs arrival_factor)")
        if out.get("arrival_factor_excess", "mean") not in AF_EXCESS_FORMS:
            raise ValueError(f"pickup: arrival_factor_excess must be one of {AF_EXCESS_FORMS}, not {out['arrival_factor_excess']!r}")
        if out.get("arrival_factor_excess", "mean") == "over" and not (out.get("arrival_factor", False) and out.get("arrival_factor_mode", "episode") == "episode"):
            raise ValueError("pickup: arrival_factor_excess 'over' is a form of the arrival factor's band mean (needs arrival_factor and arrival_factor_mode 'episode')")
        if not 0.0 <= float(out.get("pick_stand_s", 0.0)) <= 2.0:
            raise ValueError(f"pickup: pick_stand_s must be in [0, 2] s (0 = off), not {out['pick_stand_s']!r}")
        if float(out.get("pick_window_speed", 0.7)) <= 0.0 or not 1.0 <= float(out.get("pick_window_max_s", 20.0)) <= 120.0:
            raise ValueError("pickup: pick_window_speed must be > 0 and pick_window_max_s in [1, 120] s")
        if not 0.0 <= out.get("pad_overlap_share", 0.0) <= 1.0:
            raise ValueError(f"pickup: pad_overlap_share must be in [0, 1] (0 = the centre test), not {out['pad_overlap_share']!r}")
        check_draw_level(out)
        check_box_set(out)
        if out.get("aag_sigma", 0.0) < 0.0 or out.get("aag_ok", 0.5) < 0.0:
            raise ValueError("pickup: aag_sigma and aag_ok must be >= 0")
        if out.get("aag_scale", "penalty") not in ("penalty", "place"):
            raise ValueError(f"pickup: aag_scale is 'penalty' or 'place', not {out['aag_scale']!r}")
        if out.get("pick_price_scale", "") not in ("", "lift"):
            raise ValueError(f"pickup: pick_price_scale is '' or 'lift', not {out['pick_price_scale']!r}")
        if out.get("home_snap", "legacy") not in ("legacy", "home"):
            raise ValueError(f"pickup: home_snap is 'legacy' or 'home', not {out['home_snap']!r}")
        if not 0.0 <= out.get("place_zone", 0.0) <= 1.0:
            raise ValueError(f"pickup: place_zone must be in [0, 1] m, not {out['place_zone']!r}")
        if out.get("srg_rate", 0.0) < 0.0 or out.get("srg_sigma", 0.5) <= 0.0 or out.get("srg_min_s", 0.5) <= 0.0:
            raise ValueError("pickup: srg_rate must be >= 0, srg_sigma and srg_min_s > 0")
        if out.get("slg_len", 0.0) < 0.0 or out.get("slg_sigma", 0.08) <= 0.0 or out.get("swg_s", 0.0) < 0.0 or out.get("swg_sigma", 0.1) <= 0.0:
            raise ValueError("pickup: slg_len and swg_s must be >= 0, slg_sigma and swg_sigma > 0")
        if out.get("cmg_sigma", 0.0) < 0.0 or not 0.0 <= out.get("cmg_floor", 0.5) < 1.0:
            raise ValueError("pickup: cmg_sigma must be >= 0 and 0 <= cmg_floor < 1")
        if out.get("srgr_rate", 0.0) < 0.0 or out.get("srgr_sigma", 0.5) <= 0.0 or out.get("srgr_swing_s", 0.1) <= 0.0 or out.get("srgr_apex_m", 0.04) < 0.0:
            raise ValueError("pickup: srgr_rate must be >= 0, srgr_sigma and srgr_swing_s > 0, srgr_apex_m >= 0")
        if out.get("wo_boost", 1.0) < 1.0 or (out.get("wo_boost", 1.0) > 1.0 and not out.get("upright_factor_tilt_sigma2", 0.0) > 0.0):
            raise ValueError("pickup: wo_boost must be >= 1 and scales the upright_factor_walk terms, so it needs the upright factor (upright_factor_tilt_sigma2 > 0)")
        if out.get("rrg_ratio", 0.0) < 0.0 or out.get("rrg_sigma", 0.3) <= 0.0 or not 0.0 <= out.get("rrg_floor", 0.5) < 1.0:
            raise ValueError("pickup: rrg_ratio must be >= 0, rrg_sigma > 0 and 0 <= rrg_floor < 1")
        if not 0.0 <= float(out.get("arrival_factor_band_near", 0.5)) < float(out.get("arrival_factor_band_far", 2.0)):
            raise ValueError(f"pickup: arrival_factor_band_near must be in [0, arrival_factor_band_far), not {out.get('arrival_factor_band_near')!r} (arrival_factor_band_far "
                             f"{out.get('arrival_factor_band_far', 2.0)!r})")
        if out.get("rrg_ratio", 0.0) > 0.0 and not out.get("rrg_far", 4.5) > out.get("arrival_factor_band_far", 2.0):
            raise ValueError("pickup: rrg_far (the far band's outer edge) must be beyond arrival_factor_band_far")
        if out.get("lift_find_squat", 0.0) > 0.0 or out.get("lift_find_pick", 0.0) > 0.0:
            if not (0.0 <= out.get("lift_find_squat", 0.0) <= 1.0 and 0.0 <= out.get("lift_find_pick", 0.0) <= 1.0
                    and out.get("lift_find_target", 0.5) > 0.0):
                raise ValueError("pickup: lift_find_squat and lift_find_pick must be in [0, 1], lift_find_target > 0")
        if out.get("rf_legs", "both") not in ("both", "out"):
            raise ValueError(f"pickup: rf_legs is 'both' or 'out', not {out['rf_legs']!r}")
        if out.get("upright_factor_tilt_sigma2", 0.0) < 0.0 or out.get("upright_factor_arm_scale", 0.0) < 0.0 or (
                (out.get("upright_factor_tilt_sigma2", 0.0) > 0.0) != (out.get("upright_factor_arm_scale", 0.0) > 0.0)):
            raise ValueError("pickup: upright_factor_tilt_sigma2 and upright_factor_arm_scale must be both > 0 (on) or both 0 (off)")
        if out.get("sf_task", False) and out.get("sf_form", "") not in ("binary", "hold"):
            raise ValueError("pickup: sf_task (the task factor) needs sf_form 'binary' or 'hold'")
        for floor in ("sf_pick_floor", "sf_place_floor"):
            if not 0.0 <= out.get(floor, getattr(cls, floor)) <= 1.0:
                raise ValueError(f"pickup: {floor} must be in [0, 1], not {out[floor]!r}")
        if out.get("gq_legs", "both") not in GQ_LEGS:
            raise ValueError(f"pickup: gq_legs must be one of {GQ_LEGS}, not {out['gq_legs']!r}")
        if out.get("arms_band", "") not in ARMS_BAND_RULES or not out.get("arms_band_m", 1.2) > 0.0:
            raise ValueError(f"pickup: arms_band must be one of {ARMS_BAND_RULES} and arms_band_m > 0, not "
                             f"{out.get('arms_band')!r} / {out.get('arms_band_m')!r}")
        params = cls(**out)
        if params.level_counts_reached and (params.level_source != "pickup" or params.level_counts_spawn):
            raise ValueError("pickup: level_counts_reached needs level_source 'pickup' and level_counts_spawn False (the spawn rule "
                             "counts every home start, also the ones that never reach the box)")
        if params.start_lp:
            check_start_lp(params)
        if params.approach_start_probability != 0.0:
            check_approach(params)
        if params.start_fade_level != 0.0:
            check_start_fade(params)
        if params.gait_quality or params.gait_score:
            gait_quality_module.check(params)
        if params.knock_rearm:
            check_knock_rearm(params)
        if params.place_stand_gate and not (params.place_stand_speed > 0.0 and params.place_stand_s > 0.0):
            raise ValueError("pickup: the place stand gate needs place_stand_speed > 0 and place_stand_s > 0")
        if params.alt_touchdown and (params.atd_contact_m <= 0.0 or params.atd_swing_s <= 0.0):
            raise ValueError("pickup: the touch-down alternation pay needs atd_contact_m > 0 and atd_swing_s > 0")
        if params.alt_step and not (0.0 < params.alt_step_window_s < AS_AGE_CAP and params.alt_step_contact_m > 0.0):
            raise ValueError(f"pickup: the stepping gate needs 0 < alt_step_window_s < {AS_AGE_CAP} and alt_step_contact_m > 0")
        if params.alt_touchdown and params.atd_lift_m != 0.0 and params.atd_lift_m <= params.atd_contact_m:
            raise ValueError("pickup: atd_lift_m is 0 (off) or above atd_contact_m (the lift hysteresis)")
        if params.walk_out_boost_ramp and (params.walk_out_boost < 1.0 or params.wb_ramp_step <= 0.0 or params.wb_ramp_streak < 1
                                           or params.wb_ramp_check_steps < 1 or not params.arm_matched_walk_pay):
            raise ValueError("pickup: walk_out_boost_ramp needs walk_out_boost >= 1 (its top), wb_ramp_step > 0, a streak and a check of "
                             "at least 1, and arm_matched_walk_pay (the boost acts on the arm-matched walk terms)")
        if params.time_neutral:
            time_neutral_module.check(params)
        return params


DRAW_LEVEL_SOURCES = ("", "stones", "full")


def check_draw_level(out: Mapping[str, Any]) -> None:
    source = out.get("draw_level_source", "")
    if source not in DRAW_LEVEL_SOURCES:
        raise ValueError(f"pickup: draw_level_source must be one of {DRAW_LEVEL_SOURCES} ('' = off), not {source!r}")
    if source:
        axes = out.get("size_scale_axes")
        if axes is None or not out.get("size_axes_level", False):
            raise ValueError("pickup: draw_level_source grows the size_scale_axes ranges (with size_axes_level's quantile draw) from the "
                             "medium box; it needs size_scale_axes and size_axes_level")
        if not all(axes[2 * i] <= 1.0 <= axes[2 * i + 1] for i in range(3)):
            raise ValueError(f"pickup: draw_level_source needs every side's range around the medium box (lo <= 1 <= hi), not {axes!r}")
        if out.get("size_scale_range_start") is not None:
            raise ValueError("pickup: draw_level_source starts every side at the medium box; size_scale_range_start would not be read")
        if out.get("mass_full_range", False):
            raise ValueError("pickup: draw_level_source grows the mass range with the level; mass_full_range would not be read")
        if not out.get("mass_min", PickupParams.mass_min) <= out.get("mass_max", PickupParams.mass_max):
            raise ValueError("pickup: draw_level_source needs mass_min <= mass_max")
    full_at = float(out.get("draw_level_full_at", 0.0))
    if full_at != 0.0 and not (0.0 < full_at <= 1.0 and source in ("stones", "full")):
        raise ValueError(f"pickup: draw_level_full_at must be 0 (off) or in (0, 1] with draw_level_source 'stones' (or the "
                         f"evaluation's 'full'), not {full_at!r} with {source!r}")
    if out.get("any_hold_latch", False) and out.get("drop_pads_off_s", 0.0) > 0.0 and not out.get("drop_free_gap", 0.0) > 0.0:
        raise ValueError("pickup: any_hold_latch with drop_pads_off_s needs drop_free_gap > 0 (a box held on the arms with the palms off "
                         "the box would be a drop)")


# Box sets by name with half sizes (m) as x depth, y width, z height, and mass ranges (kg)
BOX_SET_KIND = "box_set"


def _box_set(name: str) -> Dict[str, Any]:
    return robot_profile.dataset(name, BOX_SET_KIND)["file"]


BOX_SETS: Dict[str, Tuple[Tuple[float, float, float], ...]] = {
    n: tuple(tuple(float(v) for v in b) for b in _box_set(n)["half_sizes"]) for n in robot_profile.dataset_names(BOX_SET_KIND)}  # type: ignore[misc]
BOX_SET_MASSES: Dict[str, Tuple[Tuple[float, float], ...]] = {
    n: tuple(tuple(float(v) for v in m) for m in _box_set(n)["mass_ranges"]) for n in robot_profile.dataset_names(BOX_SET_KIND)}  # type: ignore[misc]
BOX_SET_FOLD = 4907
BOX_SET_SMALL_FOLD = 5011
BOX_SET_MASS_MODES = ("set", "base", "ramp", "bound")
MASS_BOUND_KEY = "pickup_mass_bound"
MASS_BOUND_TOUCH_KEY = "pickup_mass_bound_touched"
MASS_BOUND_UP_MODES = ("hold", "carry")
MASS_BOUND_CARRY_KEY = "pickup_mass_bound_carry"
MASS_BOUND_DOWN_TERM = "pick_timeout"
MASS_BOUND_DROP_TERMS = ("pk_dropped", "pk_box_lost")
BOX_SET_OFF_STARTS = ("squat_start_probability", "squat_rise_probability", "squat_min_share", "walk_start_probability", "lift_find_squat")
SET_SMALL_STARTS = ("squat_start_probability", "squat_rise_probability", "squat_min_share", "walk_start_probability")


def check_box_set(out: Mapping[str, Any]) -> None:
    name = out.get("box_set", "")
    if name and name not in BOX_SETS:
        raise ValueError(f"pickup: box_set is '' (off) or one of {sorted(BOX_SETS)}, not {name!r}")
    if out.get("box_set_mass", "set") not in BOX_SET_MASS_MODES:
        raise ValueError(f"pickup: box_set_mass is one of {BOX_SET_MASS_MODES}, not {out['box_set_mass']!r}")
    if out.get("box_set_mass", "set") in ("ramp", "bound") and not out.get("draw_level_source", ""):
        raise ValueError(f"pickup: box_set_mass {out['box_set_mass']!r} reads the draw level: it needs draw_level_source")
    if out.get("box_set_mass", "set") == "bound":
        lo, hi = out.get("mass_bound_range", PickupParams.mass_bound_range)
        if not lo <= float(out.get("mass_bound_init", PickupParams.mass_bound_init)) <= hi:
            raise ValueError("pickup: mass_bound_init (bound) must lie in mass_bound_range")
        if float(out.get("mass_bound_step", PickupParams.mass_bound_step)) <= 1.0 or float(out.get("mass_bound_hold_s", 2.0)) <= 0.0:
            raise ValueError("pickup: mass_bound_step (bound) must be > 1 and mass_bound_hold_s > 0")
    if out.get("mass_bound_up", "hold") not in MASS_BOUND_UP_MODES:
        raise ValueError(f"pickup: mass_bound_up is one of {MASS_BOUND_UP_MODES}, not {out['mass_bound_up']!r}")
    if out.get("mass_bound_up", "hold") != "hold":
        if out.get("box_set_mass", "set") != "bound":
            raise ValueError("pickup: mass_bound_up moves the mass bound: it needs box_set_mass 'bound'")
        if not (float(out.get("mass_bound_rise", 0.3)) > 0.0 and float(out.get("mass_bound_shift", 0.5)) > 0.0
                and float(out.get("mass_bound_stand", 0.6)) > 0.0):
            raise ValueError("pickup: mass_bound_rise, mass_bound_shift and mass_bound_stand (carry) must be > 0 (m)")
    if out.get("box_set_mass", "set") != "set" and not name:
        raise ValueError("pickup: box_set_mass needs a box_set")
    if not 0.0 <= float(out.get("box_set_scale", 0.1)) < 0.5:
        raise ValueError(f"pickup: box_set_scale must be in [0, 0.5), not {out['box_set_scale']!r}")
    small = float(out.get("box_set_small_share", 0.0))
    if not 0.0 <= small < 1.0:
        raise ValueError(f"pickup: box_set_small_share must be in [0, 1), not {small!r}")
    if small > 0.0 and not name:
        raise ValueError("pickup: box_set_small_share draws the base box beside a box set: it needs a box_set")
    set_small = bool(out.get("set_small_squat_starts", False))
    if set_small:
        if not (name and small > 0.0):
            raise ValueError("pickup: set_small_squat_starts puts the squat / walk starts on the small-box draws beside a box "
                             "set: it needs a box_set and box_set_small_share > 0")
        if not any(float(out.get(key, getattr(PickupParams, key))) > 0.0 for key in SET_SMALL_STARTS):
            raise ValueError(f"pickup: set_small_squat_starts with every one of {SET_SMALL_STARTS} at 0 does nothing")
        if out.get("start_lp", False):
            raise ValueError("pickup: set_small_squat_starts does not combine with the adaptive draw (start_lp)")
    if name:
        on = [key for key in BOX_SET_OFF_STARTS
              if not (set_small and key in SET_SMALL_STARTS) and float(out.get(key, getattr(PickupParams, key))) > 0.0]
        if on:
            raise ValueError(f"pickup: box_set draws the episode's box from the set, but {on} start with a human frame's own "
                             "small box (SQUAT_POSE / WALK_POSE): set them to 0")
    if out.get("box_view_stones", False) and not out.get("box_view_log", False):
        raise ValueError("pickup: box_view_stones runs on the box view log's passes: it needs box_view_log")
    if int(out.get("box_view_worlds", 64)) < 1 or int(out.get("box_view_every", 5)) < 1:
        raise ValueError("pickup: box_view_worlds and box_view_every must be >= 1")


def box_set_small_split(p: PickupParams) -> float:
    return min(float(h[2]) for h in BOX_SETS[p.box_set]) * (1.0 - float(p.box_set_scale))


def box_set_small(p: PickupParams, half: jax.Array) -> jax.Array:
    if not (p.box_set and p.box_set_small_share > 0.0):
        return jnp.zeros(half.shape[:-1], dtype=bool)
    return half[..., 2] < box_set_small_split(p)


def set_small_starts(p: PickupParams, starts: jax.Array, half: jax.Array) -> jax.Array:
    if not p.set_small_squat_starts:
        return starts
    frame = (starts == SQUAT) | (starts == SQUAT_RISE) | (starts == WALK)
    return jnp.where(frame & ~box_set_small(p, half), SPAWN, starts).astype(jnp.int32)


def set_small_floor_mask(p: PickupParams, running_half: jax.Array, half: jax.Array) -> Tuple[jax.Array, jax.Array] | None:
    if not p.set_small_squat_starts:
        return None
    return box_set_small(p, running_half), box_set_small(p, half)


def base_half_z_max(p: PickupParams, base: Sequence[float]) -> float:
    if p.size_scale_axes is not None:
        top = float(p.size_scale_axes[5])
    elif p.size_scale_range is not None:
        top = float(p.size_scale_range[1])
    else:
        top = 1.0
    return float(base[2]) * max(top, 1.0)


def box_set_draw(p: PickupParams, key: jax.Array, n: int) -> Tuple[jax.Array, jax.Array]:
    boxes = jnp.asarray(BOX_SETS[p.box_set], dtype=jnp.float32)
    masses = jnp.asarray(BOX_SET_MASSES[p.box_set], dtype=jnp.float32)
    k_pick, k_scale = jax.random.split(key)
    pick = jax.random.randint(k_pick, (n,), 0, boxes.shape[0])
    s = float(p.box_set_scale)
    half = boxes[pick] * jax.random.uniform(k_scale, (n, 3), minval=1.0 - s, maxval=1.0 + s)
    lo, hi = masses[pick, 0], masses[pick, 1]
    mass = lo + (hi - lo) * jax.random.uniform(jax.random.fold_in(key, 1), (n,))
    return half, mass


def box_set_ramp_draw(p: PickupParams, set_key: jax.Array, mass_key: jax.Array, level: jax.Array, friction: jax.Array | None,
                      m0: float) -> jax.Array:
    masses = jnp.asarray(BOX_SET_MASSES[p.box_set], dtype=jnp.float32)
    n = level.shape[0]
    k_pick, _ = jax.random.split(set_key)
    # Split the key as box_set_draw does so that the same box is picked
    pick = jax.random.randint(k_pick, (n,), 0, masses.shape[0])
    lo, hi = masses[pick, 0], masses[pick, 1]
    s = jnp.clip(jnp.asarray(level, dtype=jnp.float32), 0.0, 1.0)
    m_lo, m_hi = m0 + s * (lo - m0), m0 + s * (hi - m0)
    if friction is not None and p.mass_per_friction > 0.0:
        capped = jnp.minimum(m_hi, jnp.maximum(p.mass_min, p.mass_per_friction * friction))
        m_hi = jnp.where(m_hi <= p.mass_max, capped, m_hi)
        m_lo = jnp.minimum(m_lo, m_hi)
    return m_lo + (m_hi - m_lo) * jax.random.uniform(mass_key, (n,))


def box_set_bound_draw(p: PickupParams, set_key: jax.Array, mass_key: jax.Array, level: jax.Array, friction: jax.Array | None,
                       m0: float, bound: jax.Array) -> jax.Array:
    masses = jnp.asarray(BOX_SET_MASSES[p.box_set], dtype=jnp.float32)
    n = level.shape[0]
    k_pick, _ = jax.random.split(set_key)
    pick = jax.random.randint(k_pick, (n,), 0, masses.shape[0])
    top = jnp.minimum(jnp.asarray(bound, dtype=jnp.float32), masses[pick, 1])
    s = jnp.clip(jnp.asarray(level, dtype=jnp.float32), 0.0, 1.0)
    if friction is not None and p.mass_per_friction > 0.0:
        capped = jnp.minimum(top, jnp.maximum(p.mass_min, p.mass_per_friction * friction))
        top = jnp.where(top <= p.mass_max, capped, top)
    m_lo = jnp.minimum(m0 - s * (m0 - p.mass_min), top)
    return m_lo + (top - m_lo) * jax.random.uniform(mass_key, (n,))


def base_half_of(spec: Any) -> Tuple[float, float, float]:
    """Return the half sizes (m) of the base box, which every size draw scales."""
    centre = getattr(spec.params, "centre_half", None)
    return spec.half if centre is None else centre


BODY_COLLIDER_SUFFIX = "_box_contact"


def robot_box_geoms(mj_model: mujoco.MjModel, box_body: int, box_geom: int, torso_body_name: str) -> Tuple[int, ...]:
    torso = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, torso_body_name)
    if torso < 0:
        raise ValueError(f"pickup: no body '{torso_body_name}'")
    robot_root = int(mj_model.body_rootid[torso])
    box_type, box_aff = int(mj_model.geom_contype[box_geom]), int(mj_model.geom_conaffinity[box_geom])
    out = []
    for g in range(mj_model.ngeom):
        if g == box_geom or int(mj_model.body_rootid[mj_model.geom_bodyid[g]]) != robot_root:
            continue
        if (int(mj_model.geom_contype[g]) & box_aff) or (int(mj_model.geom_conaffinity[g]) & box_type):
            out.append(g)
    return tuple(out)


def set_box_priorities(mj_model: mujoco.MjModel, box_geom: int, grasp_geoms: Tuple[int, ...]) -> None:
    if not grasp_geoms:
        raise ValueError("pickup.box_physics: no robot geom can touch the box (grasp_contacts)")
    mj_model.geom_priority[box_geom] = 1
    for g in grasp_geoms:
        mj_model.geom_priority[g] = 2
        mj_model.geom_condim[g] = max(int(mj_model.geom_condim[g]), int(mj_model.geom_condim[box_geom]))
        mj_model.geom_friction[g, 1:3] = mj_model.geom_friction[box_geom, 1:3]


def size_bounds(p: PickupParams, level: jax.Array) -> Tuple[jax.Array, jax.Array]:
    start, end = p.size_scale_range_start, p.size_scale_range
    t = jnp.clip(jnp.asarray(level, dtype=jnp.float32), 0.0, 1.0)[:, None]
    return start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t


# Squat start pose at the box. Angles in rad, lengths in m, box position relative to the root
SQUAT_POSE = {
    "joint_pos": {
        "left_hip_pitch_joint": -1.5041, "left_hip_roll_joint": 0.0331, "left_hip_yaw_joint": 0.1816,
        "left_knee_joint": 0.901, "left_ankle_pitch_joint": -0.318, "left_ankle_roll_joint": 0.1534,
        "right_hip_pitch_joint": -1.5041, "right_hip_roll_joint": -0.0331, "right_hip_yaw_joint": -0.1816,
        "right_knee_joint": 0.901, "right_ankle_pitch_joint": -0.318, "right_ankle_roll_joint": -0.1534,
        "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.3646, "left_shoulder_pitch_joint": -0.985,
        "left_shoulder_roll_joint": 0.416, "left_shoulder_yaw_joint": 0.2559, "left_elbow_joint": 0.7778,
        "left_wrist_roll_joint": -0.0045, "left_wrist_pitch_joint": 0.0972, "left_wrist_yaw_joint": -0.089,
        "right_shoulder_pitch_joint": -0.985, "right_shoulder_roll_joint": -0.416, "right_shoulder_yaw_joint": -0.2559,
        "right_elbow_joint": 0.7778, "right_wrist_roll_joint": 0.0045, "right_wrist_pitch_joint": 0.0972,
        "right_wrist_yaw_joint": 0.089,
    },
    "root_height": 0.6958, "root_pitch": 1.0446, "box_rel_pos": (0.3704, 0.0, -0.5161), "box_half": (0.18, 0.1945, 0.15),
}
# Walk start pose mid-carry. Angles in rad, velocities in rad/s and m/s (root, yaw frame)
WALK_POSE = {
    "leg_pos": {
        "left_hip_pitch_joint": -0.3451, "left_hip_roll_joint": 0.0924, "left_hip_yaw_joint": 0.4275,
        "left_knee_joint": 0.6264, "left_ankle_pitch_joint": -0.3778, "left_ankle_roll_joint": 0.1625,
        "right_hip_pitch_joint": -0.3451, "right_hip_roll_joint": -0.0924, "right_hip_yaw_joint": -0.4275,
        "right_knee_joint": 0.6264, "right_ankle_pitch_joint": -0.3778, "right_ankle_roll_joint": -0.1625,
    },
    "leg_vel": {
        "left_hip_pitch_joint": -0.0031, "left_hip_roll_joint": 0.0059, "left_hip_yaw_joint": 0.0789,
        "left_knee_joint": -0.0291, "left_ankle_pitch_joint": 0.0013, "left_ankle_roll_joint": -0.0094,
        "right_hip_pitch_joint": -0.0031, "right_hip_roll_joint": -0.0059, "right_hip_yaw_joint": -0.0789,
        "right_knee_joint": -0.0291, "right_ankle_pitch_joint": 0.0013, "right_ankle_roll_joint": 0.0094,
    },
    "root_height": 0.7663, "root_pitch": 0.1492, "root_lin_vel": (0.313, 0.0, -0.0017), "box_half": (0.18, 0.1954, 0.15),
}


def squat_pose_frames(dof_names: list) -> Dict[str, np.ndarray]:
    p = SQUAT_POSE
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    return {"joint_pos": f32([[p["joint_pos"][n] for n in dof_names]]), "root_height": f32([p["root_height"]]),
            "root_roll_pitch": f32([[0.0, p["root_pitch"]]]), "box_rel_pos": f32([p["box_rel_pos"]]), "box_rel_yaw": f32([0.0]),
            "box_half": f32([p["box_half"]]), "box_bottom": f32([p["root_height"] + p["box_rel_pos"][2] - p["box_half"][2]]),
            "alpha": f32([1.0])}


def walk_pose_frames(dof_names: list, grasp: str) -> Dict[str, np.ndarray]:
    if grasp != "p1":
        raise ValueError("pickup: the one walk pose (WALK_POSE) has the legs only: walk_start_grasp must be 'p1'")
    p = WALK_POSE
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    return {"joint_pos": f32([[p["leg_pos"].get(n, 0.0) for n in dof_names]]), "joint_vel": f32([[p["leg_vel"].get(n, 0.0) for n in dof_names]]),
            "root_height": f32([p["root_height"]]), "root_roll_pitch": f32([[0.0, p["root_pitch"]]]),
            "root_lin_vel_yaw": f32([p["root_lin_vel"]]), "root_ang_vel_yaw": f32([[0.0, 0.0, 0.0]]),
            "box_rel_pos": f32([[0.0, 0.0, 0.0]]), "box_rel_quat": f32([[1.0, 0.0, 0.0, 0.0]]), "box_half": f32([p["box_half"]])}


def _free_body(mj_model: mujoco.MjModel, name: str) -> Tuple[int, int, int, int]:
    body = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_baseLink")
    if body < 0:
        raise ValueError(f"pickup: no body '{name}_baseLink' in the model; add scene.rigid_objects['{name}']")
    joint = int(mj_model.body_jntadr[body])
    if joint < 0 or int(mj_model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError(f"pickup: '{name}' must be a free body (scene.rigid_objects, fixed: false)")
    geoms = [g for g in range(mj_model.ngeom) if int(mj_model.geom_bodyid[g]) == body]
    if len(geoms) != 1 or int(mj_model.geom_type[geoms[0]]) != int(mujoco.mjtGeom.mjGEOM_BOX):
        raise ValueError(f"pickup: '{name}' must have exactly one box geom, has {len(geoms)}")
    return int(body), int(geoms[0]), int(mj_model.jnt_qposadr[joint]), int(mj_model.jnt_dofadr[joint])


def contact_geometry(mj_model: mujoco.MjModel, geoms: Tuple[int, ...]) -> Dict[str, Any]:
    if not geoms:
        raise ValueError("pickup.place_contact_free: no robot geom can touch the box (grasp_contacts)")
    kinds = {int(mujoco.mjtGeom.mjGEOM_SPHERE): 0, int(mujoco.mjtGeom.mjGEOM_CAPSULE): 1, int(mujoco.mjtGeom.mjGEOM_BOX): 2}
    split: Tuple[list, list, list] = ([], [], [])
    for k, g in enumerate(geoms):
        kind = kinds.get(int(mj_model.geom_type[g]))
        if kind is None:
            raise ValueError(f"pickup.place_contact_free: robot geom {mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g)} is not a "
                             "sphere, capsule or box")
        split[kind].append(k)
    feet = tuple(k for k, g in enumerate(geoms)
                 if (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.geom_bodyid[g])) or "").endswith("ankle_roll_link"))
    return {"contact_geoms": tuple(int(g) for g in geoms), "contact_sizes": tuple(tuple(float(v) for v in mj_model.geom_size[g]) for g in geoms),
            "contact_kinds": tuple(tuple(part) for part in split), "contact_feet": feet}


ANY_HOLD_ARM_ROOT = "{side}_elbow_link"


def arm_geometry(mj_model: mujoco.MjModel, prefix: str, torso_body_name: str) -> Dict[str, Any]:
    torso = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, torso_body_name)
    if torso < 0:
        raise ValueError(f"pickup: no body '{torso_body_name}'")
    robot_root = int(mj_model.body_rootid[torso])
    side = np.full((mj_model.ngeom,), -1, dtype=np.int64)
    parents = np.asarray(mj_model.body_parentid)
    for k, name in enumerate(("left", "right")):
        root = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + ANY_HOLD_ARM_ROOT.format(side=name))
        if root < 0:
            raise ValueError(f"pickup.any_hold_latch: no body '{prefix + ANY_HOLD_ARM_ROOT.format(side=name)}'")
        for g in range(mj_model.ngeom):
            if not (int(mj_model.geom_contype[g]) or int(mj_model.geom_conaffinity[g])):
                continue
            body = int(mj_model.geom_bodyid[g])
            while body > 0 and body != root:
                body = int(parents[body])
            if body == root:
                side[g] = k
    if not (np.any(side == 0) and np.any(side == 1)):
        raise ValueError("pickup.any_hold_latch: an arm without collision geoms from the elbow down")
    robot = tuple(bool(int(mj_model.body_rootid[mj_model.geom_bodyid[g]]) == robot_root) for g in range(mj_model.ngeom))
    return {"arm_geom_side": tuple(int(s) for s in side), "robot_geom": robot}


def box_touches(spec: "PickupSpec", data: Any, num_envs: int) -> Tuple[jax.Array, jax.Array]:
    """Return the box's contacts with each lower arm [N, 2] and with non-robot geoms [N]."""
    from forget_me_not.environments.jax import handle_touch as handle_touch_module

    geom, world, live, dist = handle_touch_module._contacts(data, num_envs)
    ngeom = len(spec.arm_geom_side)
    g0, g1 = jnp.clip(geom[:, 0], 0, ngeom - 1), jnp.clip(geom[:, 1], 0, ngeom - 1)
    first_is_box = geom[:, 0] == spec.box_geom
    with_box = first_is_box | (geom[:, 1] == spec.box_geom)
    other = jnp.where(first_is_box, g1, g0)
    side = jnp.asarray(np.asarray(spec.arm_geom_side, dtype=np.int32))[other]
    robot = jnp.asarray(np.asarray(spec.robot_geom, dtype=bool))[other]
    hit = live & with_box & (dist <= 0.0) & (world >= 0) & (world < num_envs)
    values = jnp.stack([hit & (side == 0), hit & (side == 1), hit & ~robot], axis=-1).astype(jnp.int32)
    # Contacts that miss the box go to a spare segment, which the slice below drops
    segment = jnp.where(hit, jnp.clip(world, 0, num_envs - 1), num_envs)
    per_world = jax.ops.segment_max(values, segment, num_segments=num_envs + 1)[:-1] > 0
    return per_world[:, :2], per_world[:, 2]


BOX_POINT_SIGNS = np.asarray([(x, y, z) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0) for z in (-1.0, 0.0, 1.0)], dtype=np.float32)
CAPSULE_SAMPLES = 7


def _outside(points: jax.Array, half: jax.Array) -> jax.Array:
    """Return each point's distance outside a box of these half sizes, 0 on or inside it."""
    gap = jnp.maximum(jnp.abs(points) - half, 0.0)
    return jnp.sqrt(jnp.sum(gap * gap, axis=-1))


def _mat_vec(mat: jax.Array, vec: jax.Array) -> jax.Array:
    """Return mat @ vec over the last axes as a sum, so that no reduced-precision matmul runs."""
    return jnp.sum(mat * vec[..., None, :], axis=-1)


def _mat_t_vec(mat: jax.Array, vec: jax.Array) -> jax.Array:
    return jnp.sum(mat * vec[..., :, None], axis=-2)


def robot_box_gaps(spec: "PickupSpec", data: Any, box_pos: jax.Array, box_quat: jax.Array, half: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the box's least distance to any robot geom and to the feet geoms. Shapes [N]."""
    n = box_pos.shape[0]
    ids = np.asarray(spec.contact_geoms)
    sizes = np.asarray(spec.contact_sizes, dtype=np.float32)
    pos = data.geom_xpos[:, ids]
    mat = data.geom_xmat[:, ids].reshape(n, len(ids), 3, 3)
    gaps = []
    order = []
    spheres, capsules, boxes = (np.asarray(k, dtype=np.int64) for k in spec.contact_kinds)
    if spheres.size:
        local = inv_rotate(box_quat[:, None, :], pos[:, spheres] - box_pos[:, None, :])
        gaps.append(_outside(local, half[:, None, :]) - jnp.asarray(sizes[spheres, 0]))
        order += spheres.tolist()
    if capsules.size:
        t = jnp.linspace(-1.0, 1.0, CAPSULE_SAMPLES)
        # Index the geoms first so that the advanced index keeps the axis order
        axis = mat[:, capsules][..., :, 2]
        length = jnp.asarray(sizes[capsules, 1])
        points = pos[:, capsules, None, :] + axis[:, :, None, :] * (length[None, :, None, None] * t[None, None, :, None])
        local = inv_rotate(box_quat[:, None, None, :], points - box_pos[:, None, None, :])
        gaps.append(jnp.min(_outside(local, half[:, None, None, :]), axis=-1) - jnp.asarray(sizes[capsules, 0]))
        order += capsules.tolist()
    if boxes.size:
        signs = jnp.asarray(BOX_POINT_SIGNS)
        hb = jnp.asarray(sizes[boxes])
        rot = mat[:, boxes]
        own = pos[:, boxes, None, :] + _mat_vec(rot[:, :, None], signs[None, None] * hb[None, :, None, :])  # [N, Gb, 27, 3]
        into_box = inv_rotate(box_quat[:, None, None, :], own - box_pos[:, None, None, :])
        first = jnp.min(_outside(into_box, half[:, None, None, :]), axis=-1)
        theirs = box_pos[:, None, :] + rotate(box_quat[:, None, :], signs[None] * half[:, None, :])
        into_geom = _mat_t_vec(rot[:, :, None], theirs[:, None] - pos[:, boxes, None, :])  # [N, Gb, 27, 3]
        second = jnp.min(_outside(into_geom, hb[None, :, None, :]), axis=-1)
        gaps.append(jnp.minimum(first, second))
        order += boxes.tolist()
    every = jnp.concatenate(gaps, axis=-1)
    robot_gap = jnp.min(every, axis=-1)
    feet = [order.index(k) for k in spec.contact_feet]
    foot_gap = jnp.min(every[:, np.asarray(feet)], axis=-1) if feet else jnp.full((n,), jnp.inf)
    return robot_gap, foot_gap


@dataclasses.dataclass(frozen=True)
class PickupSpec:
    """Hold the model indices and constants of the box, the wrists and the pads."""

    params: PickupParams
    box_body: int
    box_geom: int
    box_qpos: int
    box_qvel: int
    half: Tuple[float, float, float]
    mass: float
    inertia: Tuple[float, float, float]
    wrists: Tuple[int, int]  # left, right wrist body ids
    torso: int
    pad_centre: Tuple[Tuple[float, float, float], Tuple[float, float, float]]  # each pad's centre in its wrist frame
    pad_half: Tuple[float, float, float]
    pad_yaw: Tuple[float, float]  # rotation about the wrist's z (rad)
    left_arm_dofs: Tuple[int, ...]  # DOF indices, ARM_JOINTS order
    right_arm_dofs: Tuple[int, ...]
    gravity: float
    dt: float
    grasp_geoms: Tuple[int, ...] = ()
    floor_frames: Any = None
    carry_frames: Any = None
    full_body: bool = False
    contact_geoms: Tuple[int, ...] = ()
    contact_sizes: Tuple[Tuple[float, float, float], ...] = ()
    contact_kinds: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]] = ((), (), ())
    contact_feet: Tuple[int, ...] = ()  # indices into contact_geoms
    home_box_latch: bool = False
    # Per model geom: 0 left arm, 1 right arm, -1 none
    arm_geom_side: Tuple[int, ...] = ()
    robot_geom: Tuple[bool, ...] = ()
    elbows: Tuple[int, int] = (-1, -1)
    unload: bool = False

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, dof_names: Tuple[str, ...], dt: float) -> "PickupSpec":
        term = config.command.setup_terms["locomotion_command"]
        command_params = dict(term.params or {})
        params = PickupParams.from_params(command_params.get(PARAMS_PARAM))
        grasp = config.simulator.config.grasp_contacts
        if grasp is None or not grasp.palms:
            raise ValueError("pickup: the physical box needs simulator.config.grasp_contacts with the palm pads")
        name = str(command_params[OBJECT_PARAM])
        if grasp.object != name:
            raise ValueError(f"pickup: grasp_contacts.object is '{grasp.object}', the box is '{name}'")
        box_body, box_geom, box_qpos, box_qvel = _free_body(mj_model, name)
        if not (int(mj_model.geom_contype[box_geom]) and int(mj_model.geom_conaffinity[box_geom])):
            raise ValueError("pickup: the box must collide (its bits come from grasp_contacts)")
        if float(mj_model.body_gravcomp[box_body]) != 0.0:
            raise ValueError("pickup: the box must carry its own weight (gravcomp 0)")
        stools = [name for name in legacy_stool.STOOL_BODIES if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_baseLink") >= 0]
        if stools:
            raise ValueError(f"pickup: the model has the stool bodies {stools}, and the stool is removed (config_types/legacy_stool.py)")
        prefix = next((p for p in ("", "robot_") if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, p + params.torso) >= 0), None)
        if prefix is None:
            raise ValueError(f"pickup: no torso body '{params.torso}'")
        wrists = tuple(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{side}_{grasp.palm_body}") for side in ("left", "right"))
        if min(wrists) < 0:
            raise ValueError(f"pickup: wrist bodies '{prefix}*_{grasp.palm_body}' not found")
        x, y, z = (float(v) for v in grasp.palm_offset)
        names = list(dof_names)
        grasp_geoms = robot_box_geoms(mj_model, box_body, box_geom, prefix + params.torso)
        full_body = any((mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").endswith(BODY_COLLIDER_SUFFIX) for g in grasp_geoms)
        if params.box_physics:
            set_box_priorities(mj_model, box_geom, grasp_geoms)
        unload = unload_requested(config)
        if unload:
            check_unload(params)
        return cls(
            params=params, box_body=box_body, box_geom=box_geom, box_qpos=box_qpos, box_qvel=box_qvel,
            half=tuple(float(v) for v in mj_model.geom_size[box_geom]), mass=float(mj_model.body_mass[box_body]),
            inertia=tuple(float(v) for v in mj_model.body_inertia[box_body]),
            wrists=(int(wrists[0]), int(wrists[1])),
            torso=int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + params.torso)),
            pad_centre=((x, -y, z), (x, y, z)), pad_half=tuple(float(v) for v in grasp.palm_half_size),
            pad_yaw=(-float(getattr(grasp, "palm_yaw", 0.0) or 0.0), float(getattr(grasp, "palm_yaw", 0.0) or 0.0)),
            left_arm_dofs=tuple(names.index(f"left_{joint}_joint") for joint in ARM_JOINTS),
            right_arm_dofs=tuple(names.index(f"right_{joint}_joint") for joint in ARM_JOINTS),
            gravity=float(-mj_model.opt.gravity[2]), dt=float(dt),
            floor_frames=(squat_pose_frames(list(dof_names))
                          if params.squat_start_probability + params.squat_rise_probability > 0.0 else None),
            carry_frames=(walk_pose_frames(list(dof_names), params.walk_start_grasp) if params.walk_start_probability > 0.0 else None),
            grasp_geoms=grasp_geoms,
            full_body=full_body,
            **(contact_geometry(mj_model, grasp_geoms) if params.place_contact_free else {}),
            **(arm_geometry(mj_model, prefix, prefix + params.torso) if params.any_hold_latch or unload or params.box_set_mass == "bound" else {}),
            elbows=tuple(int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{side}_elbow_link")) for side in ("left", "right")),
            unload=unload,
        )

    @property
    def base_half(self) -> Tuple[float, float, float]:
        return base_half_of(self)

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        n = num_envs
        return {
            PICKED_KEY: jnp.zeros((n,), dtype=bool), PICK_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32),
            PLACED_KEY: jnp.zeros((n,), dtype=bool), PLACE_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32),
            REST_KEY: jnp.zeros((n, 4)), HALF_KEY: jnp.broadcast_to(jnp.asarray(self.half, dtype=jnp.float32), (n, 3)),
            MASS_KEY: jnp.full((n,), self.mass), TARGET_KEY: jnp.zeros((n, 3)), SUPPORT_KEY: jnp.zeros((n,)),
            START_KEY: jnp.zeros((n,), dtype=jnp.int32),
            HELPER_T_KEY: jnp.zeros((n,), dtype=jnp.int32), PICK_STEP_KEY: jnp.full((n,), -1, dtype=jnp.int32),
            **({PICK_WINDOW_KEY: jnp.zeros((n,), dtype=jnp.int32)} if pick_window_on(self.params) else {}),
            DROPPED_KEY: jnp.zeros((n,), dtype=bool), RISE_TOP_KEY: jnp.zeros((n,)), START_POSE_KEY: jnp.zeros((n, 4)),
            **({PHYSICS_KEY: jnp.zeros((n, len(PHYSICS_COLUMNS)))} if self.params.box_physics else {}),
            **({REACH_POTENTIAL_KEY: jnp.zeros((n,)), REACH_ZONE_KEY: jnp.zeros((n,), dtype=bool),
                REACH_TERMINAL_KEY: jnp.zeros((n,), dtype=bool)} if self.params.reach_shaping else {}),
            **({SETDOWN_POTENTIAL_KEY: jnp.zeros((n,)), SETDOWN_ZONE_KEY: jnp.zeros((n,), dtype=bool),
                REACH_TERMINAL_KEY: jnp.zeros((n,), dtype=bool)} if self.params.setdown_shaping else {}),
            **({SETDOWN_ZONE_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32)} if self.params.setdown_shaping and self.params.home_fade_steps > 0 else {}),
            **({DROPS_KEY: jnp.zeros((n,), dtype=jnp.int32), DOWN_KEY: jnp.zeros((n,), dtype=bool),
                DOWN_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32), DROP_EVENT_KEY: jnp.zeros((n,), dtype=bool),
                REPICK_EVENT_KEY: jnp.zeros((n,), dtype=bool), REACH_FROZEN_KEY: jnp.zeros((n,), dtype=bool),
                SETDOWN_FROZEN_KEY: jnp.zeros((n,), dtype=bool)} if self.params.drop_repick else {}),
            **({KNOCK_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32), KNOCKS_KEY: jnp.zeros((n,), dtype=jnp.int32),
                KNOCK_EVENT_KEY: jnp.zeros((n,), dtype=bool), REARMS_KEY: jnp.zeros((n,), dtype=jnp.int32),
                REARM_EVENT_KEY: jnp.zeros((n,), dtype=bool),
                **{ONCE_LAST_KEYS[name]: jnp.zeros((n,)) for name in once_names(self.params) if name in ONCE_LAST_KEYS}}
               if self.params.knock_rearm else {}),
            **({HELD_HEIGHT_KEY: jnp.zeros((n,)), PLACE_PAY_KEY: jnp.ones((n,))} if self.params.release_graded else {}),
            **({GAIT_MATCH_KEY: jnp.ones((n,)), PROGRESS_WALK_KEY: jnp.ones((n,))} if self.params.gait_matched_box_pay else {}),
            **({LSNAP_AT_KEY: jnp.zeros((n,)), LSNAP_TAKEN_KEY: jnp.zeros((n,), dtype=bool), SETDOWN_START_H_KEY: jnp.zeros((n,)),
                LPEND_VALID_KEY: jnp.zeros((n,), dtype=bool)} if self.params.setdown_from_lift > 0.0 else {}),
            **({ASNAP_TAKEN_KEY: jnp.zeros((n,), dtype=bool)} if self.params.pick_from_arrival > 0.0 else {}),
            **({PICK_KIND_KEY: jnp.zeros((n,), dtype=jnp.int32)} if pick_kinds(self.params) else {}),
            **({HOME_BOX_KEY: jnp.zeros((n,), dtype=bool)} if self.params.level_success_home or self.home_box_latch else {}),
            **({APPROACH_BUDGET_KEY: jnp.zeros((n,))} if self.params.approach_speed_cap > 0.0 else {}),
            **({SOFT_TOUCH_KEY: jnp.zeros((n,), dtype=bool)} if self.params.soft_landing_sigma > 0.0 else {}),
            **({PSG_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32), PSG_OPEN_KEY: jnp.zeros((n,), dtype=bool),
                PSG_HOME_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32)} if self.params.place_stand_gate else {}),
            **({LAND_KEY:jnp.zeros((n,), dtype=bool)} if self.params.place_contact_free else {}),
            **({TOUCHED_KEY: jnp.zeros((n,), dtype=bool)} if self.params.place_contact_free else {}),
            **({PLACE_FOOT_KEY: jnp.zeros((n,), dtype=bool), PLACE_SINCE_KEY: jnp.zeros((n,), dtype=jnp.int32)}
               if self.params.place_contact_free else {}),
            **({PADS_OFF_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32)} if self.params.drop_pads_off_s > 0.0 else {}),
            **({HOME_MAT_KEY: jnp.zeros((n, 7)), ROBOT_ON_MAT_KEY: jnp.zeros((n,), dtype=bool)} if self.params.place_home_mat else {}),
            **({PLACE_REST_D2_KEY: jnp.zeros((n,))} if self.params.place_rest_kernel else {}),
            **({ONCE_KEYS[name]: jnp.zeros((n,)) for name in once_names(self.params)}),
            **({LAND_Q_KEY: jnp.ones((n,))} if self.params.land_factor_sigma > 0.0 else {}),
            **({SB_PHI_KEY: jnp.zeros((n,)), SB_PAID_KEY: jnp.zeros((n, SB_EVENTS), dtype=bool), SB_PHASE_STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32),
                SB_TERMINAL_KEY: jnp.zeros((n,), dtype=bool), SB_CARRY_D0_KEY: jnp.ones((n,))} if self.params.sb_task else {}),
            SB_ARRIVED_KEY: jnp.zeros((n,), dtype=bool), SB_DECIDED_KEY: jnp.zeros((n,), dtype=bool),
            **({KEEP_CLEAR_KEY: jnp.ones((n,))} if self.params.keep_clear_m > 0.0 else {}),
            **({APPROACH_D_KEY: jnp.zeros((n,))} if self.params.approach_start_probability > 0.0 else {}),
            **({gait_quality_module.GQ_PARTS_KEY: jnp.ones((n, len(gait_quality_module.PARTS))),
                gait_quality_module.GQ_MASK_KEY: jnp.zeros((n, 2), dtype=bool)} if self.params.gait_quality or self.params.gait_score else {}),
            **({gait_quality_module.GS_SUM_KEY: jnp.zeros((n,)), gait_quality_module.GS_COUNT_KEY: jnp.zeros((n,))}
               if self.params.gait_score else {}),
            **({ATD_CONTACT_KEY: jnp.ones((n, 2), dtype=bool), ATD_AIR_KEY: jnp.zeros((n, 2)), ATD_LAST_KEY: jnp.full((n,), -1, dtype=jnp.int32),
                ATD_PAY_KEY: jnp.zeros((n,)), ATD_PARTS_KEY: jnp.zeros((n, 2)), ATD_LEGS_KEY: jnp.zeros((n, 2), dtype=bool)}
               if self.params.alt_touchdown else {}),
            **({AS_STANCE_KEY: jnp.full((n,), -1, dtype=jnp.int32), AS_AGE_KEY: jnp.full((n,), AS_AGE_CAP),
                AS_CHANGED_KEY: jnp.zeros((n,), dtype=bool), AS_LEGS_KEY: jnp.zeros((n, 2), dtype=bool),
                AS_LAST_D_KEY: jnp.zeros((n,))} if self.params.alt_step else {}),
            **(time_neutral_module.initial_state(n) if self.params.time_neutral else {}),
            **({BOX_PUSH_EVENT_KEY: jnp.zeros((n,), dtype=bool), BOX_PUSHES_KEY: jnp.zeros((n,), dtype=jnp.int32)}
               if self.params.box_push_interval_s > 0.0 else {}),
            **({BOX_PUSH_DV_KEY: jnp.zeros((n, 3), dtype=jnp.float32)}
               if self.params.box_push_interval_s > 0.0 and self.params.box_push_in_eval else {}),
            **(grip_push_fresh_state(n) if self.params.grip_push_interval_s > 0.0 else {}),
            **({PROGRESS_WALK_KEY: jnp.ones((n,))} if self.params.time_neutral and not self.params.gait_matched_box_pay else {}),
            **({MASS_BOUND_TOUCH_KEY: jnp.zeros((n,), dtype=bool)} if self.params.box_set_mass == "bound" else {}),
            **({MASS_BOUND_CARRY_KEY: jnp.zeros((n,), dtype=jnp.int32)}
               if self.params.box_set_mass == "bound" and self.params.mass_bound_up == "carry" else {}),
            **({UNLOAD_U_KEY: jnp.zeros((n,), dtype=jnp.float32), UNLOAD_EMA_KEY: jnp.zeros((n,), dtype=jnp.float32)}
               if self.unload else {}),
        }

    def level(self, difficulty: jax.Array, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
        if self.params.level_source == "pickup":
            if internal_state is None or LEVEL_KEY not in internal_state:
                raise ValueError("pickup: level_source 'pickup' needs the per-world level in internal_state")
            return internal_state[LEVEL_KEY]
        if self.params.level_source != "difficulty":
            raise ValueError(f"pickup: level_source must be 'difficulty' or 'pickup', got {self.params.level_source!r}")
        return jnp.clip(difficulty * self.params.level_scale, 0.0, 1.0)

    def draw_level(self, difficulty: jax.Array, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
        source = self.params.draw_level_source
        if not source:
            return self.level(difficulty, internal_state)
        stones = jnp.clip(jnp.asarray(difficulty, dtype=jnp.float32), 0.0, 1.0)
        if source == "full":
            return jnp.ones_like(stones)
        full_at = self.params.draw_level_full_at
        return jnp.minimum(stones / full_at, 1.0) if full_at > 0.0 else stones

    def persistent_state(self, num_envs: int, num_dof: int | None = None) -> Dict[str, jax.Array]:
        # Stored as scalars so that the merge at a reset keeps them
        state = {f"{key}_{name}": jnp.zeros(()) for key in RATE_KEYS for name in start_names(self.params)}
        if self.params.knock_rearm:
            state.update({key: jnp.zeros(()) for key in KNOCK_RATE_KEYS})
        if self.params.level_source == "pickup":
            state[LEVEL_KEY] = jnp.full((num_envs,), float(self.params.level_init), dtype=jnp.float32)
        if self.params.box_set_mass == "bound":
            state[MASS_BOUND_KEY] = jnp.full((num_envs,), float(self.params.mass_bound_init), dtype=jnp.float32)
        if self.params.squat_curriculum:
            state.update({SQUAT_DMIN_KEY: jnp.full((), float(self.params.squat_dmin_init), dtype=jnp.float32), SQUAT_STREAK_KEY: jnp.zeros((), dtype=jnp.int32),
                          SQUAT_CHECK_KEY: jnp.zeros((), dtype=jnp.int32)})
        if self.params.walk_out_boost_ramp:
            state.update({WB_LEVEL_KEY: jnp.ones((), dtype=jnp.float32), WB_STREAK_KEY: jnp.zeros((), dtype=jnp.int32),
                          WB_CHECK_KEY: jnp.zeros((), dtype=jnp.int32)})
        if self.params.carry_from_pick > 0.0:
            if num_dof is None:
                raise ValueError("pickup: carry_from_pick needs the DOF count for its snapshots")
            n = num_envs
            state.update({SNAP_VALID_KEY: jnp.zeros((n,), dtype=bool), SNAP_Q_KEY: jnp.zeros((n, num_dof)), SNAP_QD_KEY: jnp.zeros((n, num_dof)),
                          SNAP_ROOT_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), SNAP_ROOT_VEL_KEY: jnp.zeros((n, 6)),
                          SNAP_BOX_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), SNAP_BOX_VEL_KEY: jnp.zeros((n, 6)),
                          SNAP_HALF_KEY: jnp.broadcast_to(jnp.asarray(self.half), (n, 3)), SNAP_MASS_KEY: jnp.full((n,), self.mass)})
        if self.params.place_from_home > 0.0:
            if num_dof is None:
                raise ValueError("pickup: place_from_home needs the DOF count for its snapshots")
            n = num_envs
            state.update({HSNAP_VALID_KEY: jnp.zeros((n,), dtype=bool), HSNAP_Q_KEY: jnp.zeros((n, num_dof)), HSNAP_QD_KEY: jnp.zeros((n, num_dof)),
                          HSNAP_ROOT_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), HSNAP_ROOT_VEL_KEY: jnp.zeros((n, 6)),
                          HSNAP_BOX_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), HSNAP_BOX_VEL_KEY: jnp.zeros((n, 6)),
                          HSNAP_HALF_KEY: jnp.broadcast_to(jnp.asarray(self.half), (n, 3)), HSNAP_MASS_KEY: jnp.full((n,), self.mass, dtype=jnp.float32)})
        if self.params.setdown_from_lift > 0.0:
            if num_dof is None:
                raise ValueError("pickup: setdown_from_lift needs the DOF count for its lift snapshots")
            n = num_envs
            values = {LSNAP_Q_KEY: jnp.zeros((n, num_dof)), LSNAP_QD_KEY: jnp.zeros((n, num_dof)), LSNAP_ROOT_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0),
                      LSNAP_ROOT_VEL_KEY: jnp.zeros((n, 6)), LSNAP_BOX_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), LSNAP_BOX_VEL_KEY: jnp.zeros((n, 6)),
                      LSNAP_GAP_KEY: jnp.zeros((n,))}
            state.update(values)
            state.update({LPEND_KEYS[key]: value for key, value in values.items()})
            state.update({LSNAP_VALID_KEY: jnp.zeros((n,), dtype=bool), LSNAP_HALF_KEY: jnp.broadcast_to(jnp.asarray(self.half), (n, 3)),
                          LSNAP_MASS_KEY: jnp.full((n,), self.mass, dtype=jnp.float32)})
        if self.params.pick_from_arrival > 0.0:
            if num_dof is None:
                raise ValueError("pickup: pick_from_arrival needs the DOF count for its arrival snapshots")
            n = num_envs
            state.update({ASNAP_VALID_KEY: jnp.zeros((n,), dtype=bool), ASNAP_Q_KEY: jnp.zeros((n, num_dof)), ASNAP_QD_KEY: jnp.zeros((n, num_dof)),
                          ASNAP_ROOT_KEY: jnp.zeros((n, 7)).at[:, 3].set(1.0), ASNAP_ROOT_VEL_KEY: jnp.zeros((n, 6)),
                          ASNAP_HALF_KEY: jnp.broadcast_to(jnp.asarray(self.half), (n, 3)), ASNAP_MASS_KEY: jnp.full((n,), self.mass, dtype=jnp.float32)})
        for name in pick_kinds(self.params):
            state.update({f"{key}_{name}": jnp.zeros(()) for key in RATE_KEYS})
        if self.params.level_success_home:
            state.update({f"pickup_rate_{what}_lvl{b}": jnp.zeros(()) for what in ("homebox", "placed") for b in range(LEVEL_BINS)})
        if self.params.place_contact_free:
            state.update({key: jnp.zeros(()) for key in LAND_STATS})
            state[PLACE_FOOT_MEAN_KEY] = jnp.zeros(())
        if self.params.place_stand_gate:
            state.update({key: jnp.zeros(()) for key in PSG_STATS})
        if self.params.time_neutral:
            state.update(time_neutral_module.persistent_state())
        if self.params.setdown_curriculum:
            state.update({SETDOWN_H_KEY: jnp.full((), float(self.params.setdown_h_start), dtype=jnp.float32), SETDOWN_STREAK_KEY: jnp.zeros((), dtype=jnp.int32),
                          SETDOWN_CHECK_KEY: jnp.zeros((), dtype=jnp.int32)})
        if self.params.approach_start_probability > 0.0:
            state.update({APPROACH_DMAX_KEY: jnp.full((), float(self.params.approach_d_init), dtype=jnp.float32),
                          APPROACH_STREAK_KEY: jnp.zeros((), dtype=jnp.int32), APPROACH_CHECK_KEY: jnp.zeros((), dtype=jnp.int32)})
        if self.params.start_lp:
            state.update({key: jnp.zeros((), dtype=jnp.float32) for key in lp_state_keys(self.params)})
        return state

    def rate_update(self, internal_state: Mapping[str, Any], done: jax.Array, dropped_now: jax.Array) -> Dict[str, jax.Array]:
        start = internal_state[START_KEY]
        outcomes = (lifted_once(internal_state), internal_state[PLACED_KEY], dropped_now)
        out = {}
        typed = start_type_mask(self.params, internal_state)
        for key, outcome in zip(RATE_KEYS, outcomes):
            for k, name in enumerate(start_names(self.params)):
                old = internal_state[f"{key}_{name}"]
                mask = (done & typed(k)).astype(jnp.float32)
                count = jnp.sum(mask)
                mean = jnp.sum(mask * outcome.astype(jnp.float32)) / jnp.maximum(count, 1.0)
                weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
                out[f"{key}_{name}"] = old + weight * (mean - old)
        if self.params.level_success_home and "difficulty" in internal_state:
            b = jnp.clip(jnp.floor(internal_state["difficulty"] * LEVEL_BINS), 0, LEVEL_BINS - 1).astype(jnp.int32)
            for lvl in range(LEVEL_BINS):
                mask = (done & (start == SPAWN) & (b == lvl)).astype(jnp.float32)
                count = jnp.sum(mask)
                weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
                for what, outcome in (("homebox", internal_state[HOME_BOX_KEY]), ("placed", internal_state[PLACED_KEY])):
                    old = internal_state[f"pickup_rate_{what}_lvl{lvl}"]
                    mean = jnp.sum(mask * outcome.astype(jnp.float32)) / jnp.maximum(count, 1.0)
                    out[f"pickup_rate_{what}_lvl{lvl}"] = old + weight * (mean - old)
        for kind, name in enumerate(PICK_KIND_NAMES, start=1):
            if name not in pick_kinds(self.params):
                continue
            for key, outcome in zip(RATE_KEYS, outcomes):
                old = internal_state[f"{key}_{name}"]
                mask = (done & (start == PICK) & (internal_state[PICK_KIND_KEY] == kind)).astype(jnp.float32)
                count = jnp.sum(mask)
                mean = jnp.sum(mask * outcome.astype(jnp.float32)) / jnp.maximum(count, 1.0)
                weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
                out[f"{key}_{name}"] = old + weight * (mean - old)
        if self.params.start_lp:
            out.update(lp_update(self.params, internal_state, done))
        if self.params.knock_rearm:
            out.update(knock_rate_update(internal_state, done))
        return out

    def level_update(self, internal_state: Mapping[str, Any], done: jax.Array, terminated: jax.Array,
                     strength_gate: float = 0.0, reached: jax.Array | None = None,
                     box_failed: jax.Array | None = None) -> Dict[str, jax.Array]:
        """Raise the box level after a clean pick-up and lower it after an episode without one."""
        if self.params.level_source != "pickup":
            return {}
        start = internal_state[START_KEY]
        counts = done & ((start == PICK) | ((start == SPAWN) & self.params.level_counts_spawn))
        if self.params.approach_start_probability > 0.0:
            counts = counts & ~((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_APPROACH))
        if self.params.knocked_pick_share > 0.0:
            counts = counts & ~((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_KNOCKED))
        picked = internal_state[PICKED_KEY]
        if DROPS_KEY in internal_state:
            # With drop_repick a dropped episode goes on, so the drop count marks it
            picked = picked & (internal_state[DROPS_KEY] == 0)
        up = counts & picked & ~terminated
        if self.params.level_counts_reached:
            if reached is None or box_failed is None:
                raise ValueError("pickup: level_counts_reached needs env.py's reached (the pick window's clock) and box_failed")
            home = done & (start == SPAWN) & reached
            up = up | (home & picked & internal_state[PLACED_KEY])
        if strength_gate > 0.0:
            from forget_me_not.environments.jax import curriculum as curriculum_module

            up = up & (internal_state[curriculum_module.PENALTY_SCALE_KEY] >= float(strength_gate))
        down = counts & ~lifted_once(internal_state)
        if self.params.level_counts_reached:
            failed = box_failed
            if DROPS_KEY in internal_state:
                failed = failed | (internal_state[DROPS_KEY] > 0)
            down = down | ((counts | home) & failed)
            up = up & ~down
        level = internal_state[LEVEL_KEY] + jnp.where(up, self.params.level_up, 0.0) - jnp.where(down, self.params.level_down, 0.0)
        return {LEVEL_KEY: jnp.clip(level, 0.0, 1.0)}

    def draw_physics(self, key: jax.Array, n: int) -> jax.Array:
        """Draw the episode's box physics. Shape [N, 16], columns as PHYSICS_COLUMNS."""
        p = self.params
        keys = jax.random.split(key, 12)
        u = lambda k, rng, shape=(n,): jax.random.uniform(k, shape, minval=rng[0], maxval=rng[1])  # noqa: E731
        hand_dmin, ground_dmin = u(keys[4], p.contact_dmin_range), u(keys[9], p.contact_dmin_range)
        cols = [u(keys[0], p.hand_friction_range), u(keys[1], p.ground_friction_range),
                u(keys[2], p.contact_timeconst_range), u(keys[3], p.contact_dampratio_range), hand_dmin,
                jnp.maximum(u(keys[5], p.contact_dmax_range), hand_dmin), u(keys[6], p.contact_width_range),
                u(keys[7], p.contact_timeconst_range), u(keys[8], p.contact_dampratio_range), ground_dmin,
                jnp.maximum(u(keys[10], p.contact_dmax_range), ground_dmin), u(keys[11], p.contact_width_range)]
        if p.box_soft_share > 0.0:
            k_on, k_give = jax.random.split(jax.random.fold_in(key, 2))
            give = u(k_give, p.box_soft_give_range)
            ss, gives = (jnp.asarray([row[i] for row in BOX_SOFT_GIVE_TABLE], dtype=jnp.float32) for i in (0, 1))
            on = jax.random.uniform(k_on, (n,)) < p.box_soft_share
            if p.box_soft_mode == "timeconst":
                tcs, tgives = (jnp.asarray([row[i] for row in BOX_SOFT_TC_TABLE], dtype=jnp.float32) for i in (0, 1))
                cols[2] = jnp.where(on, jnp.maximum(cols[2], jnp.interp(give, tgives, tcs)), cols[2])
            else:
                soft = jnp.where(on, jnp.interp(give, gives, ss), 0.0)
                tc, dmin, width = BOX_SOFT_END
                cols[2] = cols[2] + soft * (tc - cols[2])
                cols[4] = cols[4] + soft * (dmin - cols[4])
                cols[5] = jnp.maximum(cols[5], cols[4])
                cols[6] = cols[6] + soft * (width - cols[6])
        k_com, k_inertia = jax.random.split(jax.random.fold_in(key, 1))
        com = jax.random.uniform(k_com, (n, 3), minval=-p.com_offset_share, maxval=p.com_offset_share)
        inertia = u(k_inertia, p.inertia_scale_range)
        return jnp.concatenate([jnp.stack(cols, axis=-1), com, inertia[:, None]], axis=-1).astype(jnp.float32)

    def write_box(self, mjx_model: Any, half: jax.Array, mass: jax.Array, physics: jax.Array | None = None) -> Any:
        from forget_me_not.environments.jax.randomization import _per_world as per_world_leaf
        from forget_me_not.environments.jax.terrain import _per_world

        n = half.shape[0]
        geom_size = _per_world(mjx_model.geom_size, n).at[:, self.box_geom].set(half)
        rbound = _per_world(mjx_model.geom_rbound, n).at[:, self.box_geom].set(jnp.sqrt(jnp.sum(half * half, axis=-1)))
        replace = {"geom_size": geom_size, "geom_rbound": rbound}
        if getattr(mjx_model, "geom_aabb", None) is not None:
            aabb = _per_world(mjx_model.geom_aabb, n)
            if aabb.ndim == 3 and aabb.shape[-1] == 6:
                aabb = aabb.at[:, self.box_geom, 3:6].set(half)
            elif aabb.ndim == 4:  # [N, ngeom, 2, 3]: centre, half
                aabb = aabb.at[:, self.box_geom, 1, :].set(half)
            replace["geom_aabb"] = aabb
        body_mass = per_world_leaf(mjx_model.body_mass, n, 1).at[:, self.box_body].set(mass)
        full = 2.0 * half
        inertia = mass[:, None] / 12.0 * jnp.stack([full[:, 1] ** 2 + full[:, 2] ** 2, full[:, 0] ** 2 + full[:, 2] ** 2,
                                                    full[:, 0] ** 2 + full[:, 1] ** 2], axis=-1)
        if physics is not None:
            inertia = inertia * physics[:, 15:16]
        body_inertia = per_world_leaf(mjx_model.body_inertia, n, 2).at[:, self.box_body, :].set(inertia)
        replace.update(body_mass=body_mass, body_inertia=body_inertia)
        if physics is not None:
            if not self.params.box_physics:
                raise ValueError("pickup.write_box: physics given but box_physics is off (the priorities were not set)")
            grasp = jnp.asarray(self.grasp_geoms, dtype=jnp.int32)
            dtype = mjx_model.geom_friction.dtype
            friction = per_world_leaf(mjx_model.geom_friction, n, 2)
            friction = friction.at[:, self.box_geom, 0].set(physics[:, 1].astype(dtype))
            friction = friction.at[:, grasp, 0].set(jnp.broadcast_to(physics[:, 0:1], (n, grasp.shape[0])).astype(dtype))
            solref = per_world_leaf(mjx_model.geom_solref, n, 2)
            solref = solref.at[:, self.box_geom, :].set(physics[:, 7:9].astype(solref.dtype))
            solref = solref.at[:, grasp, :].set(jnp.broadcast_to(physics[:, None, 2:4], (n, grasp.shape[0], 2)).astype(solref.dtype))
            solimp = per_world_leaf(mjx_model.geom_solimp, n, 2)
            mid_power = jnp.broadcast_to(jnp.asarray([0.5, 2.0], dtype=solimp.dtype), (n, 2))
            ground_imp = jnp.concatenate([physics[:, 9:12].astype(solimp.dtype), mid_power], axis=-1)
            hand_imp = jnp.concatenate([physics[:, 4:7].astype(solimp.dtype), mid_power], axis=-1)
            solimp = solimp.at[:, self.box_geom, :].set(ground_imp)
            solimp = solimp.at[:, grasp, :].set(jnp.broadcast_to(hand_imp[:, None, :], (n, grasp.shape[0], 5)))
            ipos = per_world_leaf(mjx_model.body_ipos, n, 2).at[:, self.box_body, :].set((physics[:, 12:15] * half).astype(mjx_model.body_ipos.dtype))
            replace.update(geom_friction=friction, geom_solref=solref, geom_solimp=solimp, body_ipos=ipos)
        return mjx_model.tree_replace(replace)

    def draw(self, key: jax.Array, level: jax.Array, friction: jax.Array | None = None,
             bound: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        """Draw each environment's box at its level. Returns half [N, 3] (m) and mass [N] (kg)."""
        # Call unbound so that a stand-in spec without this class's methods works
        if not self.params.box_set:
            return PickupSpec._draw_size_mass(self, key, level, friction)
        half, mass = box_set_draw(self.params, jax.random.fold_in(key, BOX_SET_FOLD), level.shape[0])
        if self.params.box_set_mass == "base":
            _, mass = PickupSpec._draw_size_mass(self, key, level, friction)
        elif self.params.box_set_mass == "ramp":
            mass = box_set_ramp_draw(self.params, jax.random.fold_in(key, BOX_SET_FOLD), jax.random.split(key)[1], level, friction,
                                     float(self.mass))
        elif self.params.box_set_mass == "bound":
            if bound is None:
                raise ValueError("pickup: box_set_mass 'bound' draws under each world's mass bound: draw needs bound (MASS_BOUND_KEY)")
            mass = box_set_bound_draw(self.params, jax.random.fold_in(key, BOX_SET_FOLD), jax.random.split(key)[1], level, friction,
                                      float(self.mass), bound)
        if self.params.box_set_small_share > 0.0:
            if base_half_z_max(self.params, base_half_of(self)) >= box_set_small_split(self.params):
                raise ValueError("pickup: box_set_small_share: the base box's highest half height reaches the set's lowest, so "
                                 "the small box cannot be told from the set's by its height")
            small_half, small_mass = PickupSpec._draw_size_mass(self, key, level, friction)
            small = jax.random.uniform(jax.random.fold_in(key, BOX_SET_SMALL_FOLD), (level.shape[0],)) < float(self.params.box_set_small_share)
            half = jnp.where(small[:, None], small_half.astype(half.dtype), half)
            mass = jnp.where(small, small_mass.astype(mass.dtype), mass)
        return half, mass

    def _draw_size_mass(self, key: jax.Array, level: jax.Array, friction: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        p = self.params
        n = level.shape[0]
        k_size, k_mass = jax.random.split(key)
        base = jnp.broadcast_to(jnp.asarray(base_half_of(self), dtype=jnp.float32), (n, 3))
        if p.draw_level_source:
            return self._draw_from_medium(k_size, k_mass, base, level, friction)
        rng = p.size_scale_range
        low, high = (None, None) if rng is None else (rng[0], rng[1]) if p.size_scale_range_start is None else size_bounds(p, level)
        half = base if rng is None else base * jax.random.uniform(k_size, (n, 3), minval=low, maxval=high)
        if p.size_scale_axes is not None and p.size_axes_level:
            axes = p.size_scale_axes
            lows = jnp.asarray([axes[0], axes[2], axes[4]], dtype=jnp.float32)[None, :]
            highs = jnp.asarray([axes[1], axes[3], axes[5]], dtype=jnp.float32)[None, :]
            if p.size_scale_range_start is not None:
                t = jnp.clip(jnp.asarray(level, dtype=jnp.float32), 0.0, 1.0)[:, None]
                start = p.size_scale_range_start
                lows, highs = start[0] + (lows - start[0]) * t, start[1] + (highs - start[1]) * t
            q = axis_quantiles(p, k_size, n)
            half = base * (lows + (highs - lows) * q)
        elif p.size_scale_axes is not None:
            axes = p.size_scale_axes
            lows = jnp.asarray([axes[0], axes[2], axes[4]], dtype=jnp.float32)
            highs = jnp.asarray([axes[1], axes[3], axes[5]], dtype=jnp.float32)
            half = base * (lows + (highs - lows) * jax.random.uniform(k_size, (n, 3)))
        elif rng is not None and p.size_common_share > 0.0:
            k_common, k_pick = jax.random.split(jax.random.fold_in(k_size, 1))
            common = jax.random.uniform(k_common, (n, 1), minval=low, maxval=high)
            if p.size_common_corners > 0.0:
                k_corner, k_end = jax.random.split(jax.random.fold_in(k_size, 2))
                end = jnp.where(jax.random.uniform(k_end, (n, 1)) < 0.5, low, high)
                common = jnp.where(jax.random.uniform(k_corner, (n, 1)) < p.size_common_corners, end, common)
            use = jax.random.uniform(k_pick, (n, 1)) < p.size_common_share
            half = jnp.where(use, base * common, half)
        top = p.mass_min + (p.mass_max - p.mass_min) * (jnp.ones_like(level) if p.mass_full_range else level)
        if friction is not None and p.mass_per_friction > 0.0:
            top = jnp.minimum(top, jnp.maximum(p.mass_min, p.mass_per_friction * friction))
        mass = p.mass_min + (top - p.mass_min) * jax.random.uniform(k_mass, (n,))
        return half, mass

    def _draw_from_medium(self, k_size: jax.Array, k_mass: jax.Array, base: jax.Array, level: jax.Array,
                          friction: jax.Array | None) -> Tuple[jax.Array, jax.Array]:
        p = self.params
        n = base.shape[0]
        s = jnp.clip(jnp.asarray(level, dtype=jnp.float32), 0.0, 1.0)[:, None]
        axes = p.size_scale_axes
        lo = jnp.asarray([axes[0], axes[2], axes[4]], dtype=jnp.float32)[None, :]
        hi = jnp.asarray([axes[1], axes[3], axes[5]], dtype=jnp.float32)[None, :]
        lows, highs = 1.0 - s * (1.0 - lo), 1.0 + s * (hi - 1.0)
        half = base * (lows + (highs - lows) * axis_quantiles(p, k_size, n))
        m0 = float(self.mass)
        if not p.mass_min <= m0 <= p.mass_max:
            raise ValueError(f"pickup.draw_level_source: the medium box's mass {m0} kg lies outside [mass_min, mass_max]")
        m_lo, m_hi = m0 - s[:, 0] * (m0 - p.mass_min), m0 + s[:, 0] * (p.mass_max - m0)
        if friction is not None and p.mass_per_friction > 0.0:
            m_hi = jnp.minimum(m_hi, jnp.maximum(p.mass_min, p.mass_per_friction * friction))
            m_lo = jnp.minimum(m_lo, m_hi)
        mass = m_lo + (m_hi - m_lo) * jax.random.uniform(k_mass, (n,))
        return half, mass

    def carry_centre_local(self, half: jax.Array) -> jax.Array:
        """Return the carried box's centre in the torso frame. Shape [N, 3]."""
        p = self.params
        if p.box_set:
            centre_z = jnp.full_like(half[:, 2], p.carry_bottom + float(np.asarray(base_half_of(self))[2]))
            pose = jnp.stack([p.box_set_carry_back + half[:, 0], jnp.zeros_like(half[:, 0]), centre_z], axis=-1)
            if p.box_set_small_share > 0.0:
                base = jnp.stack([p.carry_back + half[:, 0], jnp.zeros_like(half[:, 0]), p.carry_bottom + half[:, 2]], axis=-1)
                pose = jnp.where(box_set_small(p, half)[:, None], base, pose)
            return pose
        return jnp.stack([p.carry_back + half[:, 0], jnp.zeros_like(half[:, 0]), p.carry_bottom + half[:, 2]], axis=-1)

    def arm_pose(self, table_hw: Tuple[float, ...], table_q: Tuple[Tuple[float, ...], ...], half_width: jax.Array) -> Tuple[jax.Array, jax.Array]:
        hw = jnp.asarray(table_hw, dtype=jnp.float32)
        q = jnp.asarray(table_q, dtype=jnp.float32)
        left = jnp.stack([jnp.interp(half_width, hw, q[:, j]) for j in range(7)], axis=-1)
        return left, left * jnp.asarray(MIRROR, dtype=jnp.float32)

    def start_arms(self, half_width: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return the pre-grasp (left, right) and grasp (left, right) arm angles, each [N, 7]."""
        if self.full_body:
            pre, grip = self.arm_pose(GRASP_HW_FULL, PREGRASP_Q_FULL, half_width), self.arm_pose(GRASP_HW_FULL, GRASP_Q_FULL, half_width)
        else:
            pre, grip = self.arm_pose(PREGRASP_HW, PREGRASP_Q, half_width), self.arm_pose(GRASP_HW, GRASP_Q, half_width)
        return pre[0], pre[1], grip[0], grip[1]


def axis_quantiles(p: PickupParams, k_size: jax.Array, n: int) -> jax.Array:
    q = jax.random.uniform(k_size, (n, 3))
    if p.size_common_share > 0.0:
        k_common, k_pick = jax.random.split(jax.random.fold_in(k_size, 1))
        common = jax.random.uniform(k_common, (n, 1))
        if p.size_common_corners > 0.0:
            k_corner, k_end = jax.random.split(jax.random.fold_in(k_size, 2))
            end = jnp.where(jax.random.uniform(k_end, (n, 1)) < 0.5, 0.0, 1.0)
            common = jnp.where(jax.random.uniform(k_corner, (n, 1)) < p.size_common_corners, end, common)
        q = jnp.where(jax.random.uniform(k_pick, (n, 1)) < p.size_common_share, common, q)
    return q


def _conj(q: jax.Array) -> jax.Array:
    return q * jnp.asarray([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def inv_rotate(quat: jax.Array, vec: jax.Array) -> jax.Array:
    return rotate(_conj(quat), vec)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PickupView:
    """Hold one step's box, pad and task state. World frame unless a field says otherwise."""

    box_pos: jax.Array
    box_quat: jax.Array  # [N, 4] wxyz
    box_vel: jax.Array
    box_angvel: jax.Array  # [N, 3] body frame
    half: jax.Array
    mass: jax.Array
    bottom: jax.Array
    cos_tilt: jax.Array
    pad_local: jax.Array  # [N, 2, 3] pad centres, box frame
    pad_depth: jax.Array  # [N, 2] m, > 0 pressed into the face
    pad_face_gap: jax.Array
    pad_clear: jax.Array
    pad_mid: jax.Array
    rel_yaw: jax.Array  # [N, 3] box centre, pelvis yaw frame
    axes_yaw: jax.Array  # [N, 6] box x and z axes, yaw frame
    vel_yaw: jax.Array
    carry_err: jax.Array
    target_yaw: jax.Array
    target_err: jax.Array  # [N, 2] xy distance, height over target
    support_gap: jax.Array  # [N] lowest corner above its rest floor
    rest_shift: jax.Array
    reach: jax.Array
    picked: jax.Array
    placed: jax.Array
    phase: jax.Array
    home: jax.Array  # [N] bool, the command's phase is 3
    # The fields below are None when their config switch is off
    pick_open: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    robot_gap: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    foot_gap: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    sb_phase_steps: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    pads_off_steps: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    mat_box_in: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    mat_dz: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    mat_robot_in: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    target_d2: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    place_rest_d2: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    pad_overlap: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    pad_depth_over: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    box_arm_touch: jax.Array | None = dataclasses.field(default=None, kw_only=True)
    box_other_touch: jax.Array | None = dataclasses.field(default=None, kw_only=True)


def _yaw_of_wxyz(q: jax.Array) -> jax.Array:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_frame(vec: jax.Array, yaw: jax.Array) -> jax.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1], vec[..., 2]], axis=-1)


CORNER_SIGNS = np.asarray([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=np.float32)
PAD_POINTS = np.concatenate([CORNER_SIGNS, np.zeros((1, 3), dtype=np.float32)], axis=0)
# Cells over the pad's contact face along its length (x) and height (z)
PAD_PATCH_GRID = (24, 8)


def pad_patch_offsets(pad_half: Tuple[float, float, float], side: float, yaw: float) -> np.ndarray:
    nx, nz = PAD_PATCH_GRID
    cy, sy_ = math.cos(yaw), math.sin(yaw)
    out = []
    for i in range(nx):
        x = ((i + 0.5) / nx * 2.0 - 1.0) * pad_half[0]
        for j in range(nz):
            z = ((j + 0.5) / nz * 2.0 - 1.0) * pad_half[2]
            y = -side * pad_half[1]
            out.append((x * cy - y * sy_, x * sy_ + y * cy, z))
    return np.asarray(out, dtype=np.float32)


def patch_overlap(points_local: jax.Array, half: jax.Array, side: float) -> Tuple[jax.Array, jax.Array]:
    """Return the share of a pad's patch over the side face and its deepest depth. Shapes [N]."""
    over = (jnp.abs(points_local[..., 0]) <= half[:, None, 0]) & (jnp.abs(points_local[..., 2]) <= half[:, None, 2])
    share = jnp.mean(over.astype(jnp.float32), axis=-1)
    depth = half[:, None, 1] - side * points_local[..., 1]
    depth_over = jnp.max(jnp.where(over, depth, -jnp.inf), axis=-1)
    return share, depth_over


def reset_home(p: PickupParams, env_origin: jax.Array, start_position: jax.Array) -> jax.Array:
    return start_position if p.fit_mats else env_origin


def home_snapshot_origin(p: PickupParams, env_origin: jax.Array, start_position: jax.Array) -> jax.Array:
    return reset_home(p, env_origin, start_position) if p.home_snap == "home" else env_origin


def place_zone_distance(p: PickupParams, dxy: jax.Array, phase: jax.Array) -> jax.Array:
    if p.place_zone <= 0.0:
        return dxy
    return jnp.where(phase == 3, jnp.maximum(dxy - p.place_zone, 0.0), dxy)


def home_mat_parts(mat: jax.Array, box_xy: jax.Array, root_xy: jax.Array, bottom: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Test the box and the root against the start platform [N, 7] (centre, half sizes, yaw)."""
    half = mat[:, 3:5]
    box_uv = _mat_frame(box_xy, mat[:, :2], mat[:, 6])
    root_uv = _mat_frame(root_xy, mat[:, :2], mat[:, 6])
    return (jnp.all(jnp.abs(box_uv) <= half, axis=-1), bottom - (mat[:, 2] + mat[:, 5]),
            jnp.all(jnp.abs(root_uv) <= half, axis=-1))


def compute_view(spec: PickupSpec, data: Any, internal_state: Mapping[str, Any], root_pos: jax.Array, root_quat_wxyz: jax.Array,
                 phase: jax.Array, pick_open: jax.Array | None = None) -> PickupView:
    p = spec.params
    q = data.qpos
    box_pos = q[:, spec.box_qpos : spec.box_qpos + 3]
    box_quat = q[:, spec.box_qpos + 3 : spec.box_qpos + 7]
    box_quat = box_quat / jnp.maximum(jnp.sqrt(jnp.sum(box_quat * box_quat, axis=-1, keepdims=True)), 1e-9)
    box_vel = data.qvel[:, spec.box_qvel : spec.box_qvel + 3]
    box_angvel = data.qvel[:, spec.box_qvel + 3 : spec.box_qvel + 6]
    half = internal_state[HALF_KEY]
    n = half.shape[0]
    corners = box_pos[:, None, :] + rotate(box_quat[:, None, :], half[:, None, :] * jnp.asarray(CORNER_SIGNS)[None])
    bottom = jnp.min(corners[..., 2], axis=-1)
    cos_tilt = rotate(box_quat, jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0]), (n, 3)))[:, 2]
    pad_local, depth, face_gap, clear = [], [], [], []
    overlap, depth_over = [], []
    ph = spec.pad_half
    for k, (wrist, side) in enumerate(zip(spec.wrists, (1.0, -1.0))):
        w_pos = data.xpos[:, wrist]
        w_quat = data.xquat[:, wrist]
        centre = jnp.asarray(spec.pad_centre[k], dtype=jnp.float32)
        c_world = w_pos + rotate(w_quat, jnp.broadcast_to(centre, (n, 3)))
        c_local = inv_rotate(box_quat, c_world - box_pos)
        # The contact face of the left pad is its -y side, of the right pad its +y side
        cy, sy_ = math.cos(spec.pad_yaw[k]), math.sin(spec.pad_yaw[k])
        corners = [(sx * ph[0], -side * ph[1], sz * ph[2]) for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        offsets = jnp.asarray([[centre_x * cy - centre_y * sy_, centre_x * sy_ + centre_y * cy, centre_z]
                               for centre_x, centre_y, centre_z in corners], dtype=jnp.float32)
        f_world = w_pos[:, None, :] + rotate(w_quat[:, None, :], (centre[None] + offsets)[None])
        f_local = inv_rotate(box_quat[:, None, :], f_world - box_pos[:, None, :])
        # The left pad sits on the box's +y face, the right pad on -y
        y_face = side * f_local[..., 1]
        depth.append(jnp.max(half[:, 1:2] - y_face, axis=-1))
        gx = jnp.maximum(jnp.abs(c_local[:, 0]) - half[:, 0], 0.0)
        gz = jnp.maximum(jnp.abs(c_local[:, 2]) - half[:, 2], 0.0)
        face_gap.append(jnp.sqrt(gx * gx + gz * gz))
        points = [(sx * ph[0], sy * ph[1], sz * ph[2]) for sx, sy, sz in PAD_POINTS.tolist()]
        p_offsets = jnp.asarray([[x * cy - y * sy_, x * sy_ + y * cy, z] for x, y, z in points], dtype=jnp.float32)
        p_world = w_pos[:, None, :] + rotate(w_quat[:, None, :], (centre[None] + p_offsets)[None])
        p_local = inv_rotate(box_quat[:, None, :], p_world - box_pos[:, None, :])
        outside = jnp.maximum(jnp.abs(p_local) - half[:, None, :], 0.0)
        clear.append(jnp.min(jnp.sqrt(jnp.sum(outside * outside, axis=-1)), axis=-1))
        pad_local.append(c_local)
        if p.pad_overlap_share > 0.0:
            g_offsets = jnp.asarray(pad_patch_offsets(ph, side, spec.pad_yaw[k]))
            g_world = w_pos[:, None, :] + rotate(w_quat[:, None, :], (centre[None] + g_offsets)[None])
            g_local = inv_rotate(box_quat[:, None, :], g_world - box_pos[:, None, :])
            share_k, depth_k = patch_overlap(g_local, half, side)
            overlap.append(share_k)
            depth_over.append(depth_k)
    pad_local = jnp.stack(pad_local, axis=1)
    pad_depth = jnp.stack(depth, axis=-1)
    pad_face_gap = jnp.stack(face_gap, axis=-1)
    pad_clear = jnp.stack(clear, axis=-1)
    pad_mid = box_pos + rotate(box_quat, 0.5 * (pad_local[:, 0] + pad_local[:, 1]))
    yaw = _yaw_of_wxyz(root_quat_wxyz)
    rel_yaw = _yaw_frame(box_pos - root_pos, yaw)
    x_axis = rotate(box_quat, jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0]), (n, 3)))
    z_axis = rotate(box_quat, jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0]), (n, 3)))
    axes_yaw = jnp.concatenate([_yaw_frame(x_axis, yaw), _yaw_frame(z_axis, yaw)], axis=-1)
    vel_yaw = _yaw_frame(box_vel, yaw)
    torso_pos, torso_quat = data.xpos[:, spec.torso], data.xquat[:, spec.torso]
    carry_local = inv_rotate(torso_quat, box_pos - torso_pos)
    carry_err = jnp.sqrt(jnp.sum((carry_local - spec.carry_centre_local(half)) ** 2, axis=-1))
    target = internal_state[TARGET_KEY]
    target_yaw = _yaw_frame(target - root_pos, yaw)
    dxy = jnp.sqrt(jnp.sum((box_pos[:, :2] - target[:, :2]) ** 2, axis=-1))
    extra = {}
    if overlap:
        extra.update(pad_overlap=jnp.stack(overlap, axis=-1), pad_depth_over=jnp.stack(depth_over, axis=-1))
    if p.any_hold_latch or getattr(spec, "unload", False) or p.box_set_mass == "bound":
        arms, other = box_touches(spec, data, n)
        extra.update(box_arm_touch=arms, box_other_touch=other)
    if p.place_rest_kernel:
        extra.update(target_d2=dxy * dxy + (bottom - target[:, 2]) ** 2, place_rest_d2=internal_state[PLACE_REST_D2_KEY])
    if p.place_home_mat:
        box_in, mat_dz, robot_in = home_mat_parts(internal_state[HOME_MAT_KEY], box_pos[:, :2], root_pos[:, :2], bottom)
        extra.update(mat_box_in=box_in, mat_dz=mat_dz, mat_robot_in=robot_in)
    dxy = place_zone_distance(p, dxy, phase)
    target_err = jnp.stack([dxy, bottom - target[:, 2]], axis=-1)
    rest = internal_state[REST_KEY]
    support_gap = bottom - internal_state[SUPPORT_KEY]
    rest_shift = jnp.sqrt(jnp.sum((box_pos[:, :2] - rest[:, :2]) ** 2, axis=-1))
    reach = jnp.sqrt(jnp.sum((root_pos[:, :2] - box_pos[:, :2]) ** 2, axis=-1))
    robot_gap, foot_gap = robot_box_gaps(spec, data, box_pos, box_quat, half) if p.place_contact_free else (None, None)
    if p.drop_repick and DROPS_KEY in internal_state:
        # After a drop the box is picked up again from the flat floor
        support_gap = jnp.where(internal_state[DROPS_KEY] > 0, bottom - SETDOWN_FLOOR_Z, support_gap)
    return PickupView(box_pos=box_pos, box_quat=box_quat, box_vel=box_vel, box_angvel=box_angvel, half=half,
                      mass=internal_state[MASS_KEY], bottom=bottom, cos_tilt=cos_tilt, pad_local=pad_local, pad_depth=pad_depth,
                      pad_face_gap=pad_face_gap, pad_clear=pad_clear, pad_mid=pad_mid, rel_yaw=rel_yaw, axes_yaw=axes_yaw, vel_yaw=vel_yaw,
                      carry_err=carry_err, target_yaw=target_yaw, target_err=target_err, support_gap=support_gap,
                      rest_shift=rest_shift, reach=reach, picked=internal_state[PICKED_KEY], placed=internal_state[PLACED_KEY],
                      phase=phase, home=phase == 3, pick_open=pick_open, robot_gap=robot_gap, foot_gap=foot_gap,
                      sb_phase_steps=internal_state.get(SB_PHASE_STEPS_KEY) if p.sb_task else None,
                      pads_off_steps=internal_state.get(PADS_OFF_STEPS_KEY) if p.drop_pads_off_s > 0.0 else None, **extra)


def pad_on(p: PickupParams, v: PickupView) -> jax.Array:
    if p.pad_overlap_share > 0.0:
        if v.pad_overlap is None or v.pad_depth_over is None:
            raise ValueError("pickup.pad_overlap_share: the view has no pad overlap (compute_view with pad_overlap_share > 0)")
        return (v.pad_depth_over >= -p.face_tol) & (v.pad_overlap >= p.pad_overlap_share)
    return (v.pad_depth >= -p.face_tol) & (v.pad_face_gap <= 0.0)


def pads_on(p: PickupParams, v: PickupView) -> jax.Array:
    return jnp.all(pad_on(p, v), axis=-1)


def arms_hold(p: PickupParams, v: PickupView) -> jax.Array:
    if v.box_arm_touch is None or v.box_other_touch is None:
        raise ValueError("pickup.any_hold_latch: the view has no box contacts (compute_view with any_hold_latch)")
    return jnp.all(v.box_arm_touch, axis=-1) & ~v.box_other_touch


def box_held(p: PickupParams, v: PickupView) -> jax.Array:
    if v.box_arm_touch is None:
        raise ValueError("pickup: the view has no box arm contacts (compute_view with pk_unload or box_set_mass 'bound')")
    return pads_on(p, v) | jnp.all(v.box_arm_touch, axis=-1)


def hold_now(p: PickupParams, v: PickupView) -> jax.Array:
    if not p.any_hold_latch:
        return pads_on(p, v)
    return pads_on(p, v) | arms_hold(p, v)


def held_upright(p: PickupParams, v: PickupView) -> jax.Array:
    if not p.pick_tilt_test:
        return jnp.ones_like(v.cos_tilt, dtype=bool)
    return v.cos_tilt >= math.cos(p.pick_tilt)


def pick_test(p: PickupParams, v: PickupView) -> jax.Array:
    return (v.support_gap >= p.lift_height) & hold_now(p, v) & held_upright(p, v)


def box_face_up(v: PickupView) -> jax.Array:
    """Return the cosine between world up and the box face nearest to it. Shape [N]."""
    w, x, y, z = (v.box_quat[:, i] for i in range(4))
    ax, ay, az = 2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)
    return jnp.maximum(jnp.maximum(jnp.abs(ax), jnp.abs(ay)), jnp.abs(az))


def upright_cos(p: PickupParams, v: PickupView) -> jax.Array:
    return box_face_up(v) if p.tilt_any_face else v.cos_tilt


def resting_on_target(p: PickupParams, v: PickupView) -> jax.Array:
    speed = jnp.sqrt(jnp.sum(v.box_vel * v.box_vel, axis=-1))
    return ((jnp.abs(v.target_err[:, 1]) <= p.place_height_tol) & (v.target_err[:, 0] <= p.place_xy)
            & (speed <= p.place_speed) & (upright_cos(p, v) >= math.cos(p.place_tilt)))


def released(p: PickupParams, v: PickupView) -> jax.Array:
    if p.release_test == "face":
        out = jnp.all(v.pad_depth <= -p.release_distance, axis=-1)
    else:
        out = jnp.all(v.pad_clear >= p.release_distance, axis=-1)
    if p.any_hold_latch:
        if v.box_arm_touch is None:
            raise ValueError("pickup.any_hold_latch: the view has no box contacts (compute_view with any_hold_latch)")
        out = out & ~jnp.any(v.box_arm_touch, axis=-1)
    return out


def release_fraction(p: PickupParams, v: PickupView) -> jax.Array:
    off = -v.pad_depth if p.release_test == "face" else v.pad_clear
    return jnp.mean(jnp.clip(off / p.release_distance, 0.0, 1.0), axis=-1)


def on_home_mat(p: PickupParams, v: PickupView) -> jax.Array:
    return v.mat_robot_in & (v.phase >= 2)


def over_home_mat(p: PickupParams, v: PickupView) -> jax.Array:
    return on_home_mat(p, v) & v.mat_box_in


def resting_on_home_mat(p: PickupParams, v: PickupView) -> jax.Array:
    speed = jnp.sqrt(jnp.sum(v.box_vel * v.box_vel, axis=-1))
    return (over_home_mat(p, v) & (jnp.abs(v.mat_dz) <= p.place_height_tol) & (speed <= p.place_speed)
            & (upright_cos(p, v) >= math.cos(p.place_tilt)))


def place_test(p: PickupParams, v: PickupView) -> jax.Array:
    if p.place_home_mat:
        out = v.picked & resting_on_home_mat(p, v) & released(p, v)
    else:
        out = v.home & v.picked & resting_on_target(p, v) & released(p, v)
    if p.place_contact_free:
        if v.robot_gap is None:
            raise ValueError("pickup.place_contact_free: the view has no robot gap (compute_view with the spec's contact geoms)")
        out = out & (v.robot_gap > p.place_contact_gap)
    return out


def release_pay(p: PickupParams, held_height: jax.Array) -> jax.Array:
    span = max(p.release_height_max - p.release_full_height, 1e-6)
    frac = jnp.clip((held_height - p.release_full_height) / span, 0.0, 1.0)
    return 1.0 - (1.0 - p.release_low_pay) * frac


def graded_place_pay(internal_state: Mapping[str, Any], placed: jax.Array, value: jax.Array) -> jax.Array:
    if PLACE_PAY_KEY not in internal_state:
        return value
    return jnp.where(placed, value * internal_state[PLACE_PAY_KEY], value)


def drop_to_pick(p: PickupParams, internal_state: Mapping[str, Any], drop_now: jax.Array, v: PickupView) -> Dict[str, jax.Array]:
    """Reset the pick-up state where the box dropped this step, so that the episode goes on."""
    d = drop_now
    yaw = _yaw_of_wxyz(v.box_quat)
    rest = jnp.concatenate([v.box_pos, yaw[:, None]], axis=-1)
    out = {PICKED_KEY: internal_state[PICKED_KEY] & ~d,
           PICK_COUNT_KEY: jnp.where(d, 0, internal_state[PICK_COUNT_KEY]).astype(jnp.int32),
           REST_KEY: jnp.where(d[:, None], rest, internal_state[REST_KEY]),
           DROPS_KEY: (internal_state[DROPS_KEY] + d.astype(jnp.int32)).astype(jnp.int32),
           DOWN_KEY: internal_state[DOWN_KEY] | d,
           DOWN_STEPS_KEY: jnp.where(d, 0, internal_state[DOWN_STEPS_KEY]).astype(jnp.int32),
           DROP_EVENT_KEY: d}
    if REACH_ZONE_KEY in internal_state:
        out[REACH_ZONE_KEY] = internal_state[REACH_ZONE_KEY] & ~d
    if SETDOWN_ZONE_KEY in internal_state:
        out[SETDOWN_ZONE_KEY] = internal_state[SETDOWN_ZONE_KEY] & ~d
        out[SETDOWN_FROZEN_KEY] = internal_state[SETDOWN_FROZEN_KEY] | d
    return out


def check_knock_rearm(p: PickupParams) -> None:
    if not (p.knock_shift_m > 0.0 and p.knock_turn_deg > 0.0 and p.knock_gap_m >= 0.0 and p.knock_speed > 0.0 and p.knock_rest_s > 0.0
            and p.knock_floor_m > 0.0 and int(p.knock_rearm_max) >= 1):
        raise ValueError("pickup.knock_rearm needs knock_shift_m, knock_turn_deg, knock_speed, knock_rest_s and knock_floor_m over 0, "
                         "knock_gap_m of 0 or more and knock_rearm_max of 1 or more")
    if not p.place_contact_free:
        raise ValueError("pickup.knock_rearm needs place_contact_free (its free test reads the robot-box gap, robot_gap)")


def knock_rest_steps(p: PickupParams) -> int:
    return max(1, int(round(p.knock_rest_s / PROGRESS_DT)))


def _fold_half_turn(angle: jax.Array) -> jax.Array:
    """Fold the angle to [-pi/2, pi/2], since a box turned by pi stands on the same faces."""
    return angle - jnp.pi * jnp.round(angle / jnp.pi)


def knock_turn(internal_state: Mapping[str, Any], v: PickupView) -> jax.Array:
    """Return the box's folded yaw change from its start pose (rad). Shape [N], in [0, pi/2]."""
    return jnp.abs(_fold_half_turn(_yaw_of_wxyz(v.box_quat) - internal_state[REST_KEY][:, 3]))


def knock_test(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView) -> jax.Array:
    """Return whether the box left its start pose and now rests free on its floor. Shape [N]."""
    if v.robot_gap is None:
        raise ValueError("pickup.knock_rearm: the view has no robot gap (compute_view with place_contact_free)")
    knocked_now = (v.rest_shift > p.knock_shift_m) | (knock_turn(internal_state, v) > math.radians(p.knock_turn_deg))
    speed = jnp.sqrt(jnp.sum(v.box_vel * v.box_vel, axis=-1))
    free = released(p, v) & (v.robot_gap > p.knock_gap_m)
    on_floor = jnp.abs(v.support_gap) <= p.knock_floor_m
    test = ~v.picked & ~v.placed & knocked_now & (speed < p.knock_speed) & free & on_floor
    if DOWN_KEY in internal_state:
        test = test & ~internal_state[DOWN_KEY]
    return test


def knock_stand_point(p: PickupParams, box_xy: jax.Array, yaw: jax.Array, half: jax.Array) -> jax.Array:
    along = p.pick_standoff + half[:, 0]
    return box_xy - along[:, None] * jnp.stack([jnp.cos(yaw), jnp.sin(yaw)], axis=-1)


def knock_rearm(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView, out: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    limit = knock_rest_steps(p)
    steps = jnp.where(knock_test(p, internal_state, v), internal_state[KNOCK_STEPS_KEY] + 1, 0)
    found = steps == limit
    rearm = found & (internal_state[REARMS_KEY] < int(p.knock_rearm_max))
    rest = out.get(REST_KEY, internal_state[REST_KEY])
    yaw = internal_state[REST_KEY][:, 3] + _fold_half_turn(_yaw_of_wxyz(v.box_quat) - internal_state[REST_KEY][:, 3])
    new_rest = jnp.concatenate([v.box_pos, yaw[:, None]], axis=-1)
    res = {KNOCK_STEPS_KEY: jnp.where(rearm, 0, steps).astype(jnp.int32),
           KNOCKS_KEY: (internal_state[KNOCKS_KEY] + found.astype(jnp.int32)).astype(jnp.int32), KNOCK_EVENT_KEY: found,
           REARMS_KEY: (internal_state[REARMS_KEY] + rearm.astype(jnp.int32)).astype(jnp.int32), REARM_EVENT_KEY: rearm,
           REST_KEY: jnp.where(rearm[:, None], new_rest, rest)}
    if GOAL_KEY in internal_state:
        goal = internal_state[GOAL_KEY]
        stand = jnp.concatenate([knock_stand_point(p, v.box_pos[:, :2], yaw, v.half), goal[:, 2:3]], axis=-1)
        res[GOAL_KEY] = jnp.where((rearm & (v.phase <= 1))[:, None], stand, goal)
    for name in once_names(p):
        if name in ONCE_LAST_KEYS:
            res[ONCE_KEYS[name]] = jnp.where(rearm, internal_state[ONCE_LAST_KEYS[name]], internal_state[ONCE_KEYS[name]]).astype(jnp.float32)
    paid = out.get(SB_PAID_KEY, internal_state.get(SB_PAID_KEY))
    if paid is not None:
        res[SB_PAID_KEY] = paid.at[:, SB_EVENTS - 1].set(paid[:, SB_EVENTS - 1] & ~rearm)
    return res


def knock_rearm_arena(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    from forget_me_not.environments.jax import arena_task

    rest = internal_state[REST_KEY]
    rearm = internal_state[REARM_EVENT_KEY] & (internal_state[arena_task.STAGE_KEY] <= arena_task.TO_GOAL)
    stand = knock_stand_point(p, rest[:, :2], rest[:, 3], internal_state[HALF_KEY])
    goal = internal_state[arena_task.GOAL_KEY]
    box = internal_state[arena_task.BOX_KEY]
    moved_box = jnp.concatenate([rest[:, :2], box[:, 2:3]], axis=-1)
    return {arena_task.GOAL_KEY: jnp.where(rearm[:, None], stand.astype(goal.dtype), goal),
            arena_task.BOX_KEY: jnp.where(rearm[:, None], moved_box.astype(box.dtype), box)}


def knock_rate_update(internal_state: Mapping[str, Any], done: jax.Array) -> Dict[str, jax.Array]:
    home = done & home_start(internal_state)
    rearmed = home & (internal_state[REARMS_KEY] > 0)
    pairs = ((home, internal_state[KNOCKS_KEY]), (home, internal_state[REARMS_KEY]), (rearmed, lifted_once(internal_state)),
             (rearmed, internal_state[PLACED_KEY]))
    out = {}
    for key, (mask, value) in zip(KNOCK_RATE_KEYS, pairs):
        m = mask.astype(jnp.float32)
        count = jnp.sum(m)
        mean = jnp.sum(m * value.astype(jnp.float32)) / jnp.maximum(count, 1.0)
        weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
        out[key] = internal_state[key] + weight * (mean - internal_state[key])
    return out


def first_contact(p: PickupParams, v: PickupView) -> jax.Array:
    """Return whether a robot geom is within place_contact_gap of the box. Shape [N]."""
    return v.robot_gap <= p.place_contact_gap


def landing_log(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any], placed_now: jax.Array) -> Dict[str, jax.Array]:
    touch = soft_touch(p, v)
    first = touch & ~internal_state[LAND_KEY]
    speed = jnp.sqrt(jnp.sum(v.box_vel * v.box_vel, axis=-1))
    tilt = jnp.degrees(jnp.arccos(jnp.clip(v.cos_tilt, -1.0, 1.0)))
    # Cap at 1 m, since the gap is inf without feet geoms
    foot = jnp.minimum(v.foot_gap, 1.0)
    contact = (v.robot_gap <= p.place_contact_gap).astype(jnp.float32)
    out = {LAND_KEY: internal_state[LAND_KEY] | touch}
    for key, mask, value in (("pickup_land_speed", first, speed), ("pickup_land_tilt_deg", first, tilt),
                             ("pickup_land_foot_gap", first, foot), ("pickup_land_contact", first, contact),
                             ("pickup_place_foot_gap", placed_now, foot),
                             ("pickup_land_gentle", first, (speed <= GENTLE_LAND_M_S).astype(jnp.float32))):
        m = mask.astype(jnp.float32)
        count = jnp.sum(m)
        mean = jnp.sum(m * value) / jnp.maximum(count, 1.0)
        weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
        out[key] = internal_state[key] + weight * (mean - internal_state[key])
    if PLACE_SINCE_KEY in internal_state:
        out.update(place_foot_log(p, v, internal_state, placed_now))
    return out


def place_foot_window_steps() -> int:
    return max(1, int(round(PLACE_FOOT_WINDOW_S / PROGRESS_DT)))


def place_foot_log(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any], placed_now: jax.Array) -> Dict[str, jax.Array]:
    window = place_foot_window_steps()
    before = internal_state[PLACE_SINCE_KEY]
    since = jnp.where(placed_now, 1, jnp.where(before > 0, jnp.minimum(before + 1, window + 1), 0)).astype(jnp.int32)
    touch = (since > 1) & (since <= window) & (v.foot_gap <= p.place_contact_gap)
    on_foot = internal_state[PLACE_FOOT_KEY] | touch
    m = (since == window).astype(jnp.float32)
    count = jnp.sum(m)
    mean = jnp.sum(m * on_foot.astype(jnp.float32)) / jnp.maximum(count, 1.0)
    weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
    old = internal_state[PLACE_FOOT_MEAN_KEY]
    return {PLACE_SINCE_KEY: since, PLACE_FOOT_KEY: on_foot, PLACE_FOOT_MEAN_KEY: old + weight * (mean - old)}


def land_quality(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    first = soft_touch(p, v) & ~internal_state[LAND_KEY]
    speed2 = jnp.sum(v.box_vel * v.box_vel, axis=-1)
    q = p.land_factor_floor + (1.0 - p.land_factor_floor) * jnp.exp(-speed2 / max(p.land_factor_sigma ** 2, 1e-12))
    return jnp.where(first, q, internal_state[LAND_Q_KEY])


def place_stand_steps(p: PickupParams) -> int:
    return max(1, int(round(p.place_stand_s / PROGRESS_DT)))


def place_stand_still(p: PickupParams, feet_over: jax.Array, root_lin_vel: jax.Array) -> jax.Array:
    down = jnp.all(feet_over <= PSG_CONTACT_M, axis=-1)
    speed = jnp.sqrt(jnp.sum(root_lin_vel[:, :2] * root_lin_vel[:, :2], axis=-1))
    return down & (speed < p.place_stand_speed)


def place_stand_update(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView, still: jax.Array,
                       placed_now: jax.Array) -> Dict[str, jax.Array]:
    steps = jnp.where(v.home & still, internal_state[PSG_STEPS_KEY] + 1, 0).astype(jnp.int32)
    home_steps = (internal_state[PSG_HOME_STEPS_KEY] + v.home.astype(jnp.int32)).astype(jnp.int32)
    was_open = internal_state[PSG_OPEN_KEY]
    now_open = was_open | (steps >= place_stand_steps(p))
    opened = now_open & ~was_open
    out = {PSG_STEPS_KEY: steps, PSG_OPEN_KEY: now_open, PSG_HOME_STEPS_KEY: home_steps}
    time_home = home_steps.astype(jnp.float32) * PROGRESS_DT
    shut = (~now_open).astype(jnp.float32)
    for key, mask, value in (("pickup_place_stand_time", opened, time_home),
                             ("pickup_place_stand_time_spawn", opened & home_start(internal_state), time_home),
                             ("pickup_place_before_stand", placed_now, shut)):
        if key not in internal_state:
            continue
        m = mask.astype(jnp.float32)
        count = jnp.sum(m)
        mean = jnp.sum(m * value) / jnp.maximum(count, 1.0)
        weight = jnp.where(count > 0, jnp.minimum(count / RATE_EPISODES, 1.0), 0.0)
        out[key] = internal_state[key] + weight * (mean - internal_state[key])
    return out


def place_stand_gated(p: PickupParams, internal_state: Mapping[str, Any], value: jax.Array) -> jax.Array:
    if not p.place_stand_gate:
        return value
    return jnp.where(internal_state[PSG_OPEN_KEY], value, 0.0)


def advance(spec: PickupSpec, internal_state: Mapping[str, Any], v: PickupView, episode_length: jax.Array,
            stand_still: jax.Array | None = None, pelvis_height: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return the task state after this step: the pick-up and place latches and their clocks."""
    p = spec.params
    can_pick = pick_test(p, v) & ~v.picked
    if v.pick_open is not None:
        can_pick = can_pick & v.pick_open
    pick_count = jnp.where(can_pick, internal_state[PICK_COUNT_KEY] + 1, 0)
    picked = v.picked | (pick_count >= p.lift_steps)
    pick_step = jnp.where(picked & ~v.picked, episode_length, internal_state[PICK_STEP_KEY])
    place_count = jnp.where(place_test(p, v) & ~v.placed, internal_state[PLACE_COUNT_KEY] + 1, 0)
    placed = v.placed | (place_count >= p.place_steps)
    out = {PICKED_KEY: picked, PICK_COUNT_KEY: pick_count.astype(jnp.int32), PLACED_KEY: placed,
           PLACE_COUNT_KEY: place_count.astype(jnp.int32), PICK_STEP_KEY: pick_step.astype(jnp.int32),
           HELPER_T_KEY: internal_state[HELPER_T_KEY] + 1}
    if p.level_success_home or spec.home_box_latch:
        out[HOME_BOX_KEY] = internal_state[HOME_BOX_KEY] | (v.home & picked)
    if p.place_home_mat:
        out[ROBOT_ON_MAT_KEY] = on_home_mat(p, v)
    if p.place_rest_kernel:
        out[PLACE_REST_D2_KEY] = jnp.where(placed & ~v.placed, v.target_d2, internal_state[PLACE_REST_D2_KEY])
    if p.drop_pads_off_s > 0.0:
        out[PADS_OFF_STEPS_KEY] = pads_off_steps(p, v)
    if p.soft_landing_sigma > 0.0:
        out[SOFT_TOUCH_KEY] = internal_state[SOFT_TOUCH_KEY] | soft_touch(p, v)
    if p.place_stand_gate:
        if stand_still is None:
            raise ValueError("pickup.place_stand_gate: advance needs the stand test (stand_still, pickup.place_stand_still)")
        out.update(place_stand_update(p, internal_state, v, stand_still, placed & ~v.placed))
    if p.place_contact_free:
        out.update(landing_log(p, v, internal_state, placed & ~v.placed))
        if TOUCHED_KEY in internal_state and v.robot_gap is not None:
            out[TOUCHED_KEY] = internal_state[TOUCHED_KEY] | first_contact(p, v)
    if p.land_factor_sigma > 0.0:
        out[LAND_Q_KEY] = land_quality(p, v, internal_state)
    if p.sb_task:
        out.update(sb_advance(p, internal_state, dataclasses.replace(v, picked=picked, placed=placed), pre=v))
    elif SB_ARRIVED_KEY in internal_state:
        out[SB_ARRIVED_KEY] = sb_arrival_latch(p, internal_state, dataclasses.replace(v, picked=picked, placed=placed))
    if p.approach_speed_cap > 0.0:
        cmd = internal_state.get("commands")
        speed = jnp.sqrt(jnp.sum(cmd[:, :2] * cmd[:, :2], axis=-1)) if cmd is not None else jnp.zeros_like(v.reach)
        out[APPROACH_BUDGET_KEY] = internal_state[APPROACH_BUDGET_KEY] + p.approach_speed_cap * speed * PROGRESS_DT
    picked_now = picked & ~v.picked
    if (p.gait_matched_box_pay or p.time_neutral) and PROGRESS_WALK_KEY in internal_state:
        # Cap the rewarded walk progress at 1.1 times the commanded speed
        turned = return_turned(p, internal_state, v)
        walk, d0 = progress_walk(v, turned, internal_state[REST_KEY][:, :2], internal_state[TARGET_KEY][:, :2])
        cmd = internal_state.get("commands")
        speed = jnp.sqrt(jnp.sum(cmd[:, :2] * cmd[:, :2], axis=-1)) if cmd is not None else jnp.zeros_like(walk)
        step = 1.1 * speed * PROGRESS_DT / d0
        out[PROGRESS_WALK_KEY] = (jnp.minimum(walk, internal_state[PROGRESS_WALK_KEY]) + step).astype(jnp.float32)
    if p.release_graded:
        holding = v.home & v.picked & ~v.placed & ~released(p, v)
        held = jnp.where(holding, jnp.maximum(v.target_err[:, 1], 0.0), internal_state[HELD_HEIGHT_KEY])
        placed_now = placed & ~v.placed
        out.update({HELD_HEIGHT_KEY: held.astype(jnp.float32),
                    PLACE_PAY_KEY: jnp.where(placed_now, release_pay(p, held), internal_state[PLACE_PAY_KEY]).astype(jnp.float32)})
    reach_frozen = None
    if p.drop_repick:
        # While the box settles after a drop, its rest pose follows it
        down = internal_state[DOWN_KEY]
        steps = internal_state[DOWN_STEPS_KEY] + 1
        settling = down & ~picked & (steps <= DROP_SETTLE_STEPS)
        rest_now = jnp.concatenate([v.box_pos, _yaw_of_wxyz(v.box_quat)[:, None]], axis=-1)
        out.update({DOWN_KEY: down & ~picked, DOWN_STEPS_KEY: jnp.where(down, steps, 0).astype(jnp.int32),
                    REPICK_EVENT_KEY: picked_now & down,
                    REST_KEY: jnp.where(settling[:, None], rest_now, internal_state[REST_KEY])})
        if p.reach_shaping:
            reach_frozen = (internal_state[REACH_FROZEN_KEY] & ~internal_state[REACH_ZONE_KEY]) | picked_now
            out[REACH_FROZEN_KEY] = reach_frozen
    if p.reach_shaping:
        # Potential of this state, which the next step's shaping reads
        latched = dataclasses.replace(v, picked=picked)
        zone = (internal_state[REACH_ZONE_KEY] | reach_zone(p, latched)) & ~picked
        phi = reach_potential(p, latched).astype(jnp.float32)
        if reach_frozen is not None:
            phi = jnp.where(reach_frozen, internal_state[REACH_POTENTIAL_KEY], phi)
        out.update({REACH_POTENTIAL_KEY: phi, REACH_ZONE_KEY: zone})
    if p.setdown_shaping:
        settled = dataclasses.replace(v, picked=picked, placed=placed)
        zone = (internal_state[SETDOWN_ZONE_KEY] | (settled.home & picked)) & ~placed
        phi_s = setdown_potential(p, settled).astype(jnp.float32)
        if p.drop_repick:
            frozen_s = internal_state[SETDOWN_FROZEN_KEY] & ~internal_state[SETDOWN_ZONE_KEY]
            phi_s = jnp.where(frozen_s, internal_state[SETDOWN_POTENTIAL_KEY], phi_s)
            out[SETDOWN_FROZEN_KEY] = frozen_s
        out.update({SETDOWN_POTENTIAL_KEY: phi_s, SETDOWN_ZONE_KEY: zone})
        if SETDOWN_ZONE_STEPS_KEY in internal_state:
            out[SETDOWN_ZONE_STEPS_KEY] = jnp.where(zone, internal_state[SETDOWN_ZONE_STEPS_KEY] + 1, 0).astype(jnp.int32)
    if p.knock_rearm:
        out.update(knock_rearm(p, internal_state, dataclasses.replace(v, picked=picked, placed=placed), out))
    if p.box_set_mass == "bound":
        out[MASS_BOUND_TOUCH_KEY] = internal_state[MASS_BOUND_TOUCH_KEY] | box_held(p, v)
        if p.mass_bound_up == "carry":
            if pelvis_height is None:
                raise ValueError("pickup.mass_bound_up 'carry': advance needs the pelvis height (pelvis_height)")
            out[MASS_BOUND_CARRY_KEY] = mass_bound_carry_count(p, internal_state, dataclasses.replace(v, picked=picked, placed=placed),
                                                               pelvis_height)
    return out


def pads_off_steps(p: PickupParams, v: PickupView) -> jax.Array:
    if v.pads_off_steps is None:
        raise ValueError("pickup.drop_pads_off_s: the view has no pads-off count (compute_view with drop_pads_off_s > 0)")
    off = released(p, v)
    # A box held in the arms is no drop
    if p.drop_free_gap > 0.0:
        if v.robot_gap is None:
            raise ValueError("pickup.drop_free_gap: the view has no robot gap (compute_view with the spec's contact geoms, place_contact_free)")
        off = off & (v.robot_gap > p.drop_free_gap)
    return jnp.where(off, v.pads_off_steps + 1, 0).astype(jnp.int32)


def pads_off_limit(p: PickupParams) -> int:
    return max(1, int(round(p.drop_pads_off_s / PROGRESS_DT)))


def dropped(p: PickupParams, v: PickupView, surface_below: jax.Array) -> jax.Array:
    """Return whether the box left the pads after the pick-up and before the place. Shape [N]."""
    on_surface = (v.bottom - surface_below) <= p.drop_touch
    if p.drop_pads_off_s > 0.0:
        far = pads_off_steps(p, v) >= pads_off_limit(p)
    else:
        far = jnp.sqrt(jnp.sum((v.box_pos - v.pad_mid) ** 2, axis=-1)) > p.drop_distance
    tipped = v.cos_tilt < math.cos(p.drop_tilt) if p.drop_tilt_test else jnp.zeros_like(far)
    if p.place_home_mat:
        over_target, near_ok, high_release = _home_mat_drop_parts(p, v, far)
        return v.picked & ~v.placed & ((on_surface & ~over_target) | (far & ~near_ok) | tipped | high_release)
    over_target = v.home & (v.target_err[:, 0] <= p.place_xy) & (jnp.abs(v.target_err[:, 1]) <= p.drop_touch + p.place_height_tol)
    near_ok = v.home & resting_on_target(p, v)
    high_release = jnp.zeros_like(far)
    if p.drop_exempt_over_target:
        dz = v.target_err[:, 1]
        near_ok = near_ok | (v.home & (v.target_err[:, 0] <= p.place_xy) & (dz <= p.release_height_max))
        high_release = v.home & released(p, v) & (dz > p.release_height_max)
    return v.picked & ~v.placed & ((on_surface & ~over_target) | (far & ~near_ok) | tipped | high_release)


def _home_mat_drop_parts(p: PickupParams, v: PickupView, far: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    dz = v.mat_dz
    over_site = over_home_mat(p, v) & (jnp.abs(dz) <= p.drop_touch + p.place_height_tol)
    near_ok = resting_on_home_mat(p, v)
    high_release = jnp.zeros_like(far)
    if p.drop_exempt_over_target:
        near_ok = near_ok | (over_home_mat(p, v) & (dz <= p.release_height_max))
        high_release = on_home_mat(p, v) & released(p, v) & (dz > p.release_height_max)
    return over_site, near_ok, high_release


DROP_READ_COLUMNS = ("outside_zone", "far_from_hands", "tipped", "high_release", "tilt_deg", "target_xy_m", "hands_ratio", "release_dz_m")


def drop_reads(p: PickupParams, v: PickupView, surface_below: jax.Array) -> jax.Array:
    """Return the parts of dropped and the values they test. Shape [N, 8], as DROP_READ_COLUMNS."""
    on_surface = (v.bottom - surface_below) <= p.drop_touch
    over_target = v.home & (v.target_err[:, 0] <= p.place_xy) & (jnp.abs(v.target_err[:, 1]) <= p.drop_touch + p.place_height_tol)
    if p.drop_pads_off_s > 0.0:
        steps = pads_off_steps(p, v)
        far = steps >= pads_off_limit(p)
        ratio = steps.astype(jnp.float32) / float(pads_off_limit(p))
    else:
        dist = jnp.sqrt(jnp.sum((v.box_pos - v.pad_mid) ** 2, axis=-1))
        far = dist > p.drop_distance
        ratio = dist / p.drop_distance
    tipped = v.cos_tilt < math.cos(p.drop_tilt) if p.drop_tilt_test else jnp.zeros_like(far)
    near_ok = v.home & resting_on_target(p, v)
    high_release = jnp.zeros_like(far)
    if p.drop_exempt_over_target:
        dz = v.target_err[:, 1]
        near_ok = near_ok | (v.home & (v.target_err[:, 0] <= p.place_xy) & (dz <= p.release_height_max))
        high_release = v.home & released(p, v) & (dz > p.release_height_max)
    if p.place_home_mat:
        over_target, near_ok, high_release = _home_mat_drop_parts(p, v, far)
    tilt = jnp.degrees(jnp.arccos(jnp.clip(v.cos_tilt, -1.0, 1.0)))
    return jnp.stack([(on_surface & ~over_target).astype(jnp.float32), (far & ~near_ok).astype(jnp.float32), tipped.astype(jnp.float32),
                      high_release.astype(jnp.float32), tilt, v.target_err[:, 0], ratio, v.target_err[:, 1]], axis=-1).astype(jnp.float32)


def drop_tests(p: PickupParams, v: PickupView, terrain_height: Any) -> jax.Array:
    """Return dropped with the set-down rule off and on. Shape [N, 2]."""
    surface = _surface_below(v, terrain_height)
    return jnp.stack([dropped(dataclasses.replace(p, drop_exempt_over_target=False), v, surface),
                      dropped(dataclasses.replace(p, drop_exempt_over_target=True), v, surface)], axis=-1)


def release_read(p: PickupParams, v: PickupView) -> jax.Array:
    """Return pads off at home (0 or 1) and the box's height over the target (m). Shape [N, 2]."""
    return jnp.stack([(v.home & released(p, v)).astype(jnp.float32), v.target_err[:, 1].astype(jnp.float32)], axis=-1)


# Keys of an evaluation that reads the strict drop test and the release height together
PAIRED_KEYS = ("strict_dropped", "release_dz", "released_prev")


def paired_init(n: int) -> Dict[str, jax.Array]:
    return {"strict_dropped": jnp.zeros((n,), dtype=bool), "release_dz": jnp.full((n,), jnp.nan, dtype=jnp.float32),
            "released_prev": jnp.zeros((n,), dtype=bool)}


def paired_step(acc: Mapping[str, jax.Array], placed_before: jax.Array, after: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    tests, read = after[DROP_TESTS_KEY], after[RELEASE_READ_KEY]
    open_now = read[:, 0] > 0.5
    onset = open_now & ~acc["released_prev"] & ~placed_before
    return {"strict_dropped": acc["strict_dropped"] | (tests[:, 0] & ~placed_before),
            "release_dz": jnp.where(onset, read[:, 1], acc["release_dz"]).astype(jnp.float32),
            "released_prev": open_now}


def paired_reset(acc: Mapping[str, jax.Array], done: jax.Array) -> Dict[str, jax.Array]:
    fresh = paired_init(done.shape[0])
    return {key: jnp.where(done, fresh[key], acc[key]) for key in PAIRED_KEYS}


def knocked(p: PickupParams, v: PickupView) -> jax.Array:
    """Return whether the box was pushed off its rest or tipped before the pick-up. Shape [N]."""
    return ~v.picked & ((v.rest_shift > p.knock_shift) | (v.cos_tilt < math.cos(p.knock_tilt)))


# Depth below its rest floor at which the box counts as lost (m)
BOX_LOST_MARGIN = 0.1


def box_lost(v: PickupView, margin: float = BOX_LOST_MARGIN) -> jax.Array:
    return ~v.picked & (v.support_gap < -float(margin))


# Raw values of the reward terms, in [0, 1]


def _at_box(p: PickupParams, v: PickupView) -> jax.Array:
    at_box = ~v.picked & (v.reach <= p.reach_radius)
    if v.pick_open is not None:
        at_box = at_box & v.pick_open
    return at_box


def pad_target_x(p: PickupParams, v: PickupView) -> jax.Array:
    """Return the x of the pads' targets in the box frame. Shape [N]."""
    if p.pad_x_from_back > 0.0:
        return -v.half[:, 0] + p.pad_x_from_back
    return jnp.full_like(v.half[:, 0], p.pad_x)


def pad_target_error(p: PickupParams, v: PickupView) -> jax.Array:
    lateral = jnp.maximum(-v.pad_depth, 0.0) + jnp.maximum(v.pad_depth - 0.005, 0.0)
    along = jnp.sqrt((v.pad_local[..., 0] - pad_target_x(p, v)[:, None]) ** 2 + v.pad_local[..., 2] ** 2)
    return jnp.sqrt(lateral * lateral + along * along)


def reach_zone(p: PickupParams, v: PickupView) -> jax.Array:
    return ~v.picked & (v.reach <= p.reach_radius)


REACH_POTENTIAL_PAD_CAP = 1.5  # m


def reach_potential(p: PickupParams, v: PickupView) -> jax.Array:
    """Return the reach potential, at most 0 and 0 at a crouched grasp. Shape [N]."""
    pelvis_over_bottom = (v.box_pos[:, 2] - v.rel_yaw[:, 2]) - v.bottom
    pads = jnp.minimum(jnp.mean(pad_target_error(p, v), axis=-1), REACH_POTENTIAL_PAD_CAP)
    return -pads - p.reach_shaping_k * jnp.maximum(pelvis_over_bottom - p.reach_shaping_crouch, 0.0)


def _hands_done(p: PickupParams, v: PickupView) -> jax.Array:
    return v.picked if p.stage_plateau else v.picked & ~v.placed


def dual_kernel(sq: jax.Array, sigma: float, sigma_near: float = 0.0, near_share: float = 0.5) -> jax.Array:
    """Return exp(-sq / sigma^2), or with sigma_near a mix of a wide and a narrow kernel."""
    wide = jnp.exp(-sq / (sigma * sigma))
    if sigma_near <= 0.0:
        return wide
    return (1.0 - near_share) * wide + near_share * jnp.exp(-sq / (sigma_near * sigma_near))


def reach_value(p: PickupParams, v: PickupView, sigma: float, sigma_near: float = 0.0, near_share: float = 0.5) -> jax.Array:
    e = pad_target_error(p, v)
    value = jnp.mean(dual_kernel(e * e, sigma, sigma_near, near_share), axis=-1)
    return jnp.where(_hands_done(p, v), 1.0, jnp.where(_at_box(p, v), value, 0.0))


def press_squeeze(v: PickupView, lo: float, hi: float, fall: float) -> jax.Array:
    d = v.pad_depth
    up = jnp.clip(d / lo, 0.0, 1.0)
    down = jnp.clip(1.0 - (d - hi) / fall, 0.0, 1.0)
    return jnp.mean(jnp.minimum(up, down) * (v.pad_face_gap <= 0.02), axis=-1)


def press_value(p: PickupParams, v: PickupView, lo: float, hi: float, fall: float) -> jax.Array:
    value = press_squeeze(v, lo, hi, fall)
    return jnp.where(_hands_done(p, v), 1.0, jnp.where(_at_box(p, v), value, 0.0))


def steady_value(p: PickupParams, v: PickupView, sigma_xy: float, sigma_tilt: float, lift_opens: float) -> jax.Array:
    value = jnp.exp(-(v.rest_shift ** 2) / (sigma_xy * sigma_xy) - (1.0 - v.cos_tilt) / sigma_tilt)
    if lift_opens > 0.0:
        value = jnp.maximum(value, jnp.clip(v.support_gap / lift_opens, 0.0, 1.0))
    return jnp.where(v.picked, 1.0, value)


def lift_value(p: PickupParams, v: PickupView) -> jax.Array:
    value = jnp.clip(v.support_gap / p.lift_height, 0.0, 1.0) * hold_now(p, v)
    return jnp.where(_hands_done(p, v), 1.0, jnp.where(_at_box(p, v), value, 0.0))


def hold_value(p: PickupParams, v: PickupView, sigma: float) -> jax.Array:
    upright = jnp.clip((upright_cos(p, v) - math.cos(p.drop_tilt)) / (1.0 - math.cos(p.drop_tilt)), 0.0, 1.0)
    value = jnp.exp(-(v.carry_err ** 2) / (sigma * sigma)) * upright
    if p.stage_plateau:
        value = jnp.where(v.home, 1.0, value)
        return jnp.where(v.placed, 1.0, jnp.where(v.picked, value, 0.0))
    return jnp.where(v.placed, 1.0, jnp.where(v.picked & ~v.home, value, 0.0))


def approach_value(p: PickupParams, v: PickupView, length: float, arrive: float) -> jax.Array:
    value = jnp.clip(1.0 - jnp.maximum(v.reach - arrive, 0.0) / length, 0.0, 1.0)
    return jnp.where(v.picked, 1.0, value)


def return_turned(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView) -> jax.Array:
    turned = internal_state.get(TURNED_KEY)
    turned = jnp.zeros_like(v.picked) if turned is None else turned.astype(bool)
    if p.home_backward:
        turned = turned & (v.phase >= 2)
    return turned


def progress_walk(v: PickupView, turned: jax.Array, rest_xy: jax.Array, target_xy: jax.Array) -> Tuple[jax.Array, jax.Array]:
    done_turn = turned | v.home
    d0 = jnp.maximum(jnp.sqrt(jnp.sum((rest_xy - target_xy) ** 2, axis=-1)), 0.5)
    return jnp.where(done_turn, jnp.clip(1.0 - v.target_err[:, 0] / d0, 0.0, 1.0), 0.0), d0


def gait_match_factor(p: PickupParams, match: jax.Array) -> jax.Array:
    span = max(p.gait_match_full - p.gait_match_zero, 1e-6)
    return jnp.clip((match - p.gait_match_zero) / span, 0.0, 1.0)


def rhythm_factor(p: PickupParams, match: jax.Array) -> jax.Array:
    band = jnp.clip((match - p.rf_zero) / max(p.rf_full - p.rf_zero, 1e-6), 0.0, 1.0)
    return p.rf_floor + (1.0 - p.rf_floor) * band


def rhythm_match_update(p: PickupParams, match: jax.Array, feet_phase_raw: jax.Array, dt: float) -> jax.Array:
    alpha = min(dt / max(p.rf_tau, dt), 1.0)
    return (1.0 - alpha) * match + alpha * jnp.clip(feet_phase_raw, 0.0, 1.0)


def gait_match_update(p: PickupParams, match: jax.Array, feet_phase_raw: jax.Array, dt: float) -> jax.Array:
    alpha = min(dt / max(p.gait_match_tau, dt), 1.0)
    return (1.0 - alpha) * match + alpha * jnp.clip(feet_phase_raw, 0.0, 1.0)


def progress_value(p: PickupParams, v: PickupView, turned: jax.Array, rest_xy: jax.Array, target_xy: jax.Array,
                   turn_share: float, walk_capped: jax.Array | None = None) -> jax.Array:
    bearing = jnp.abs(jnp.arctan2(v.target_yaw[:, 1], v.target_yaw[:, 0]))
    done_turn = turned | v.home
    face = jnp.where(done_turn, 1.0, 1.0 - bearing / math.pi)
    walk, _ = progress_walk(v, turned, rest_xy, target_xy)
    if walk_capped is not None:
        walk = jnp.minimum(walk, walk_capped)
    value = walk if p.home_backward else turn_share * face + (1.0 - turn_share) * walk
    return jnp.where(v.placed, 1.0, jnp.where(v.picked, value, 0.0))


def stand_point(p: PickupParams, target_xy: jax.Array, spawn_xy: jax.Array, half: jax.Array) -> jax.Array:
    d = target_xy - spawn_xy
    norm = jnp.sqrt(jnp.sum(d * d, axis=-1, keepdims=True))
    unit = jnp.where(norm > 1e-6, d / jnp.maximum(norm, 1e-6), 0.0)
    back = p.box_set_carry_back if p.box_set else p.carry_back
    if p.box_set and p.box_set_small_share > 0.0:
        back = jnp.where(box_set_small(p, half)[:, None], p.carry_back, p.box_set_carry_back)
    return target_xy - (back + half[:, :1] + p.stand_back) * unit


def place_xy_value(p: PickupParams, v: PickupView, sigma: float) -> jax.Array:
    dxy = v.target_err[:, 0]
    value = jnp.exp(-(dxy * dxy) / (sigma * sigma))
    return jnp.where(v.placed, 1.0, jnp.where(v.picked & v.home, value, 0.0))


def place_value(p: PickupParams, v: PickupView, sigma: float, sigma_near: float = 0.0, near_share: float = 0.5) -> jax.Array:
    dxy, dz = v.target_err[:, 0], v.target_err[:, 1]
    value = dual_kernel(dxy * dxy + dz * dz, sigma, sigma_near, near_share) * (upright_cos(p, v) >= math.cos(p.place_tilt))
    if p.place_rest_kernel:
        return jnp.where(v.placed, dual_kernel(v.place_rest_d2, sigma, sigma_near, near_share), jnp.where(v.picked & v.home, value, 0.0))
    return jnp.where(v.placed, 1.0, jnp.where(v.picked & v.home, value, 0.0))


def release_value(p: PickupParams, v: PickupView) -> jax.Array:
    value = release_fraction(p, v)
    return jnp.where(v.placed, 1.0, jnp.where(v.picked & v.home & resting_on_target(p, v), value, 0.0))


def done_value(p: PickupParams, v: PickupView) -> jax.Array:
    return v.placed.astype(jnp.float32)


# Box reward (prefix sb): one reward term covers the pick-up phase and the place phase


def sb_phases(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the pick-up phase, the place phase and the arms' handling window. Shapes [N]."""
    episode = internal_state["episode_length"]
    pick_step = internal_state[PICK_STEP_KEY]
    stood = (pick_step < 0) | ((episode - pick_step).astype(jnp.float32) * PROGRESS_DT >= p.sb_stand_s)
    pick = ~v.placed & ((~v.picked & (sb_zone_dist(p, v) <= p.sb_pick_radius)) | (v.picked & ~stood & ~v.home))
    place = v.picked & v.home & ~v.placed
    holding = pick | (v.picked & ~v.placed)
    if MT_BOX_KEY in internal_state:
        box = internal_state[MT_BOX_KEY]
        pick, place, holding = pick & box, place & box, holding & box
    return pick, place, holding


def sb_stages(p: PickupParams, v: PickupView) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the lift, the lowering onto the target and the release, each [N] in [0, 1]."""
    lift = jnp.clip(v.support_gap / p.lift_height, 0.0, 1.0) * hold_now(p, v)
    l = jnp.where(v.picked | v.placed, 1.0, jnp.where(sb_zone_dist(p, v) <= p.sb_pick_radius, lift, 0.0))
    dxy, dz = v.target_err[:, 0], v.target_err[:, 1]
    lower = jnp.clip(1.0 - jnp.maximum(dz, 0.0) / p.sb_lower_h, 0.0, 1.0) * (dxy <= p.place_xy)
    q = jnp.where(v.placed, 1.0, jnp.where(v.picked & v.home, lower, 0.0))
    e = release_value(p, v)
    return l, q, e


def home_start(internal_state: Mapping[str, Any]) -> jax.Array:
    home = internal_state[START_KEY] == START_TYPES.index("spawn")
    if APPROACH_D_KEY in internal_state:
        home = home & ~(internal_state[APPROACH_D_KEY] > 0.0)
    return home


def sb_touched(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
    now = pads_on(p, v) | v.picked | v.placed
    if internal_state is None or SB_PAID_KEY not in internal_state:
        return now
    fresh = internal_state[HELPER_T_KEY] == 0
    return now | (internal_state[SB_PAID_KEY][:, SB_EVENTS - 1] & ~fresh)


def sb_reach(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
    d = jnp.mean(pad_target_error(p, v), axis=-1)
    ramp = jnp.clip(1.0 - d / p.sb_reach_d, 0.0, 1.0)
    return jnp.where(sb_touched(p, v, internal_state), 1.0, jnp.where(sb_zone_dist(p, v) <= sb_zone(p), ramp, 0.0))


def corridor_round_trip_phase(p: PickupParams, command_phase: jax.Array, internal_state: Mapping[str, Any],
                              fell: jax.Array | None = None) -> jax.Array:
    if p.sb_level_rule == "home":
        return command_phase
    if p.sb_level_rule in LEVEL_STONE_RULES:
        if fell is None:
            raise ValueError(f"pickup: sb_level_rule {p.sb_level_rule!r} needs the episodes' falls")
        return stone_rule_phase(p.sb_level_rule, command_phase, lifted_once(internal_state), internal_state[SB_ARRIVED_KEY], fell)
    if p.level_success_home:
        return jnp.where((command_phase == 3) & ~internal_state[PICKED_KEY] & ~internal_state[PLACED_KEY], 2, command_phase)
    return jnp.where((command_phase == 3) & ~internal_state[PLACED_KEY], 2, command_phase)


def stone_rule_phase(rule: str, command_phase: jax.Array, lifted: jax.Array, arrived: jax.Array, fell: jax.Array) -> jax.Array:
    """Return the phase that the curriculum reads under a stone rule, 3 for a success."""
    no_success = jnp.where(command_phase == 3, 2, command_phase)
    if rule == "lift":
        return jnp.where(lifted, jnp.where(fell, 2, 3), no_success)
    if rule == "lift_any":
        return jnp.where(lifted, 3, no_success)
    if rule == "split":
        return jnp.where(arrived | lifted, jnp.where(fell, 2, 3), no_success)
    raise ValueError(f"pickup: not a stone rule: {rule!r}")


def wait_gates(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    """Return the command's gates. The pick-up gates the wait, the place the success count."""
    gates = {"place_gate": internal_state[PLACED_KEY]}
    if p.place_home_mat:
        gates["home_gate"] = internal_state[ROBOT_ON_MAT_KEY]
    if p.sb_level_rule != "home":
        gates["wait_gate" if p.pick_after_wait else "pickup_gate"] = internal_state[PICKED_KEY]
    if MT_BOX_KEY in internal_state:
        gates = {name: gate | ~internal_state[MT_BOX_KEY] for name, gate in gates.items()}
    return gates


def sb_zone_dist(p: PickupParams, v: PickupView) -> jax.Array:
    if p.sb_zone_from == "stand":
        return jnp.maximum(v.reach - (p.pick_standoff + v.half[:, 0]), 0.0)
    return v.reach


def outside_stand_ring(p: PickupParams, v: PickupView) -> jax.Array:
    return sb_zone_dist(p, v) > p.stand_tol_m


def sb_zone(p: PickupParams) -> float:
    return p.sb_zone_r if p.sb_zone_r > 0.0 else p.sb_pick_radius


def sb_potential(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
    l, q, e = sb_stages(p, v)
    parts = p.sb_phi_parts
    r = sb_reach(p, v, internal_state) if parts != "lift" else 0.0
    k = sb_crouch(p, v) if "crouch" in parts else 0.0
    h = sb_carry(p, v, internal_state) if "carry" in parts else 0.0
    w = sb_hold(p, v) if parts.endswith("_hold") else 0.0
    return p.sb_c * (r + k + l + h + w + q + e)


def sb_crouch(p: PickupParams, v: PickupView) -> jax.Array:
    pelvis_over_bottom = (v.box_pos[:, 2] - v.rel_yaw[:, 2]) - v.bottom
    lowering = jnp.clip((SB_STAND_PELVIS_H - pelvis_over_bottom) / (SB_STAND_PELVIS_H - p.reach_shaping_crouch), 0.0, 1.0)
    return jnp.where(v.picked | v.placed, 1.0, jnp.where(sb_zone_dist(p, v) <= sb_zone(p), lowering, 0.0))


def sb_hold(p: PickupParams, v: PickupView) -> jax.Array:
    carrying = carry_l2_value(p, v, 0.5, 0.0)
    return jnp.where(v.placed | (v.picked & v.home), 1.0, jnp.where(v.picked, carrying, 0.0))


def sb_carry(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
    if p.sb_carry_route:
        from forget_me_not.environments.jax import arena_task

        if internal_state is None or arena_task.ROUTE_SUFFIX_KEY not in internal_state:
            raise ValueError("pickup: sb_carry_route needs the arena's route (arena_task.route_home)")
        return jnp.where(v.placed, 1.0, jnp.where(v.picked, arena_task.route_progress(internal_state), 0.0))
    d = v.target_err[:, 0]
    d0 = internal_state[SB_CARRY_D0_KEY] if internal_state is not None and SB_CARRY_D0_KEY in internal_state else jnp.maximum(d, 1e-3)
    held = jnp.clip(1.0 - d / jnp.maximum(d0, 1e-3), 0.0, 1.0)
    return jnp.where(v.placed, 1.0, jnp.where(v.picked, held, 0.0))


def sb_events(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any] | None = None) -> jax.Array:
    """Return the stages done (lifted, lowered, released, placed, both pads on). Shape [N, 5]."""
    l, q, e = sb_stages(p, v)
    return jnp.stack([v.picked | v.placed, q >= 0.95, e >= 1.0, v.placed, sb_touched(p, v, internal_state)], axis=-1)


def sb_task(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the reward per second of the box task. Shape [N]."""
    p = _p()
    if not p.sb_task:
        raise ValueError("sb_task needs pickup.sb_task (the simple box's task reward form)")
    v = _pv(task)
    dt = PROGRESS_DT
    paid = internal_state[SB_PAID_KEY]
    now = sb_events(p, v, internal_state)
    new = now & ~paid
    success = new[:, 3].astype(jnp.float32) * p.sb_success / dt
    pick, place, _ = sb_phases(p, v, internal_state)
    in_phase = (pick | place).astype(jnp.float32)
    form = p.sb_task
    if form == "potential":
        phi = jnp.where(internal_state[SB_TERMINAL_KEY], 0.0, sb_potential(p, v, internal_state))
        return (p.sb_gamma * phi - internal_state[SB_PHI_KEY]) / dt + success
    if form == "bonus":
        milestones = new[:, :3] if p.sb_phi_parts == "lift" else jnp.concatenate([new[:, :3], new[:, 4:]], axis=-1)
        milestones = milestones.astype(jnp.float32)
        if (pick_stand_on(p) or pick_window_on(p)) and p.sb_phi_parts != "lift":
            milestones = milestones.at[:, -1].multiply(pick_lump_factor(p, internal_state, v))
        return jnp.sum(milestones, axis=-1) * p.sb_bonus / dt + success
    if form == "ladder":
        return sb_potential(p, v, internal_state)
    if form in ("valley", "valley_linger"):
        l, q, e = sb_stages(p, v)
        return -p.sb_valley_k * (3.0 - l - q - e) * in_phase + success
    if form == "peak_linger":
        return p.sb_peak * in_phase
    return jnp.zeros_like(v.reach)


def sb_free(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return 1 outside the two phases of the box reward and 0 inside. Shape [N]."""
    p = _p()
    pick, place, _ = sb_phases(p, _pv(task), internal_state)
    return 1.0 - (pick | place).astype(jnp.float32)


def sb_arms_free(task: Any, internal_state: Mapping[str, Any], after_place: bool = True) -> jax.Array:
    """Return 1 while the arms are free and 0 from the pick-up phase to the place. Shape [N]."""
    p = _p()
    v = _pv(task)
    _, _, holding = sb_phases(p, v, internal_state)
    if p.arm_walk_to_ring:
        holding = holding & ~(~v.picked & outside_stand_ring(p, v))
    if not after_place:
        holding = holding | v.placed
    if p.arms_band:
        holding = holding | arms_band(p, v, internal_state)
    return 1.0 - holding.astype(jnp.float32)


# Values of arms_band: off, arm terms off near the box, plus an arm penalty, posture terms off
ARMS_BAND_RULES = ("", "free", "price", "posture")
POSTURE_BAND_GF_TERMS = ("pose", "pose_arms", "pose_arms_walk", "penalty_orientation")


def posture_band_gf_terms(gait_factor: Mapping[str, float] | None) -> Tuple[str, ...]:
    return tuple(name for name in POSTURE_BAND_GF_TERMS if gait_factor is not None and name in gait_factor)


def arms_band(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415 (terminations imports this module)

    if not p.arms_band:
        return jnp.zeros(v.picked.shape, dtype=bool)
    near = internal_state[commands_module.DISTANCE_TO_GOAL_KEY] <= p.arms_band_m
    band = (v.phase <= 1) & ~v.picked & ~v.placed & near
    if MT_BOX_KEY in internal_state:
        band = band & internal_state[MT_BOX_KEY]
    return band


def sb_arms_band(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return 1 where the arms band frees pose_arms before the pick-up phase, else 0."""
    p = _p()
    if p.arms_band != "price":
        raise ValueError("sb_arms_band needs pickup.arms_band 'price'")
    v = _pv(task)
    _, _, holding = sb_phases(p, v, internal_state)
    if p.arm_walk_to_ring:
        holding = holding & ~(~v.picked & outside_stand_ring(p, v))
    return (arms_band(p, v, internal_state) & ~holding).astype(jnp.float32)


def check_arms_band(p: PickupParams, spec: Any, command_spec: Any, arena: bool, gait_factor: Mapping[str, float] | None) -> None:
    from forget_me_not.environments.jax import rewards as rewards_module  # noqa: PLC0415 (rewards imports this module)

    if arena:
        raise ValueError("pickup: arms_band is for the stepping stones box task (the arena's command goal is the route's next point)")
    if command_spec.pick_radius <= 0.0 or command_spec.approach_stop != "stand" or command_spec.wait_standoff > 0.0:
        raise ValueError("pickup: arms_band needs the command's goal at the stand point (pick_radius > 0, approach_stop 'stand', "
                         "no wait_standoff)")
    terms = {term.name: term for term in spec.terms}
    if "pose_arms" not in terms or terms["pose_arms"].gate_by != "sb_arms_free":
        raise ValueError("pickup: arms_band needs the arm pose term pose_arms gated by sb_arms_free")
    price = [name for name in ("pose_arms_band", "sb_arms_band") if name in terms]
    if p.arms_band in ("free", "posture"):
        if price:
            raise ValueError(f"pickup: arms_band {p.arms_band!r} has no band price, but the reward has {price}")
        if p.arms_band == "posture" and p.upright_factor_tilt_sigma2 <= 0.0 and not posture_band_gf_terms(gait_factor):
            raise ValueError("pickup: arms_band 'posture' needs the upright factor (upright_factor_tilt_sigma2 > 0) or a gait factor with one of "
                             f"{POSTURE_BAND_GF_TERMS}, else it is 'free'")
        return
    if len(price) != 2:
        raise ValueError("pickup: arms_band 'price' needs the reward terms pose_arms_band and sb_arms_band")
    band = terms["pose_arms_band"]
    if band.gate_by != "sb_arms_band" or band.weight >= 0.0 or rewards_module.CLAMP_EXEMPT_TAG in band.tags:
        raise ValueError("pickup: pose_arms_band must be a penalty (negative weight, not clamp-exempt) gated by sb_arms_band")
    if gait_factor is not None and "pose_arms_band" in gait_factor:
        raise ValueError("pickup: pose_arms_band is the band's subtracted price, never a gait factor term")


ARMS_WALK_BAND_M = 2.0


def sb_arms_walk(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return 1 while the arms only walk, far from the box and after the place. Shape [N]."""
    p = _p()
    v = _pv(task)
    stand_dist = jnp.maximum(v.reach - (p.pick_standoff + v.half[:, 0]), 0.0)
    walking = (~v.picked & (stand_dist > ARMS_WALK_BAND_M)) | v.placed
    if p.arms_band:
        walking = walking & ~arms_band(p, v, internal_state)
    return walking.astype(jnp.float32)


def sb_advance(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView, pre: PickupView | None = None) -> Dict[str, jax.Array]:
    fresh = internal_state[HELPER_T_KEY] == 0
    now = sb_events(p, v, internal_state)
    if p.sb_pay_latches:
        if pre is None:
            raise ValueError("pickup.sb_pay_latches: sb_advance needs the view before this step's latches (pre)")
        # Use the latches from before this step, which this step's reward saw
        now = now.at[:, 0].set(pre.picked | pre.placed).at[:, 3].set(pre.placed)
    paid = jnp.where(fresh[:, None], now, internal_state[SB_PAID_KEY] | now)
    pick, place, _ = sb_phases(p, v, internal_state)
    steps = jnp.where(pick | place, internal_state[SB_PHASE_STEPS_KEY] + 1, 0)
    out = {SB_PHI_KEY: sb_potential(p, v, internal_state).astype(jnp.float32), SB_PAID_KEY: paid,
           SB_PHASE_STEPS_KEY: steps.astype(jnp.int32)}
    if SB_CARRY_D0_KEY in internal_state:
        newly = v.picked & ~internal_state[PICKED_KEY]
        out[SB_CARRY_D0_KEY] = jnp.where(fresh | newly, jnp.maximum(v.target_err[:, 0], 1e-3), internal_state[SB_CARRY_D0_KEY])
    if SB_ARRIVED_KEY in internal_state:
        out[SB_ARRIVED_KEY] = sb_arrival_latch(p, internal_state, v)
    return out


def sb_arrival_latch(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView) -> jax.Array:
    fresh = internal_state[HELPER_T_KEY] == 0
    here = (sb_zone_dist(p, v) <= p.sb_pick_radius) | v.picked | v.placed
    return jnp.where(fresh, here, internal_state[SB_ARRIVED_KEY] | here)


def contact_sequence_value(p: PickupParams, v: PickupView, sigma: float) -> jax.Array:
    """Return WoCoCo's ordered contact goals as one value in [0, 1]. Shape [N]."""
    e = pad_target_error(p, v)
    reach = jnp.mean(jnp.exp(-(e * e) / (sigma * sigma)), axis=-1)
    lift = jnp.clip(v.support_gap / p.lift_height, 0.0, 1.0) * hold_now(p, v)
    before = jnp.where(_at_box(p, v), reach + lift, 0.0)
    hold = jnp.exp(-(v.carry_err ** 2) / 0.05 ** 2)
    dxy, dz = v.target_err[:, 0], v.target_err[:, 1]
    place = jnp.exp(-(dxy * dxy + dz * dz) / 0.1 ** 2)
    rel = release_fraction(p, v)
    carried = jnp.where(v.home, 3.0 + place + jnp.where(resting_on_target(p, v), rel, 0.0), 2.0 + hold)
    value = jnp.where(v.placed, 5.0, jnp.where(v.picked, carried, before))
    return value / 5.0


# Helper forces on the box's centre of mass, training only


def _axis_angle(q: jax.Array) -> jax.Array:
    q = jnp.where(q[..., :1] < 0.0, -q, q)
    s = jnp.sqrt(jnp.sum(q[..., 1:] * q[..., 1:], axis=-1, keepdims=True))
    angle = 2.0 * jnp.arctan2(s, q[..., :1])
    return jnp.where(s > 1e-8, q[..., 1:] / jnp.maximum(s, 1e-8) * angle, 2.0 * q[..., 1:])


def helper_wrench(spec: PickupSpec, data: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the helper's force and torque on the box in the world frame. Shape [N, 6]."""
    p = spec.params
    t = internal_state[HELPER_T_KEY].astype(jnp.float32)
    start = internal_state[START_KEY]
    mass = internal_state[MASS_KEY][:, None]
    box_pos = data.qpos[:, spec.box_qpos : spec.box_qpos + 3]
    box_quat = data.qpos[:, spec.box_qpos + 3 : spec.box_qpos + 7]
    box_vel = data.qvel[:, spec.box_qvel : spec.box_qvel + 3]
    omega_world = rotate(box_quat, data.qvel[:, spec.box_qvel + 3 : spec.box_qvel + 6])
    weight = jnp.concatenate([jnp.zeros_like(mass), jnp.zeros_like(mass), mass * spec.gravity], axis=-1)
    rest = internal_state[REST_KEY]
    span = jnp.maximum(internal_state[RISE_TOP_KEY] - rest[:, 2], p.rise_height)
    rise = jnp.clip(t / max(p.rise_steps, 1), 0.0, 1.0) * span
    ref = jnp.concatenate([rest[:, :2], rest[:, 2:3] + rise[:, None]], axis=-1)
    rise_fade = jnp.clip(1.0 - (t - p.rise_steps - p.rise_hold_steps) / max(p.rise_fade_steps, 1), 0.0, 1.0)
    rise_force = mass * (p.rise_stiffness * (ref - box_pos) - p.rise_damping * box_vel) + weight
    ref_quat = yaw_quat(rest[:, 3])
    err = _axis_angle(_quat_mul(ref_quat, _conj(box_quat)))
    base = base_half_of(spec)
    inertia = mass * (base[0] ** 2 + base[1] ** 2 + base[2] ** 2) / 3.0
    rise_torque = inertia * (p.rise_rot_stiffness * err - p.rise_rot_damping * omega_world)
    torso_pos, torso_quat = data.xpos[:, spec.torso], data.xquat[:, spec.torso]
    carry = torso_pos + rotate(torso_quat, spec.carry_centre_local(internal_state[HALF_KEY]))
    hold_fade = jnp.clip(1.0 - (t - p.hold_steps) / max(p.hold_fade_steps, 1), 0.0, 1.0)
    hold_force = mass * (p.hold_stiffness * (carry - box_pos) - p.hold_damping * box_vel) + weight
    hold_err = _axis_angle(_quat_mul(torso_quat, _conj(box_quat)))
    hold_torque = inertia * (p.rise_rot_stiffness * hold_err - p.rise_rot_damping * omega_world)
    is_rise = ((start == RISE) | (start == SQUAT_RISE))[:, None]
    is_hold = ((start == CARRY) | (start == PLACE) | (start == WALK))[:, None] & ~internal_state[PLACED_KEY][:, None]
    force = jnp.where(is_rise, rise_fade[:, None] * rise_force, jnp.where(is_hold, hold_fade[:, None] * hold_force, 0.0))
    torque = jnp.where(is_rise, rise_fade[:, None] * rise_torque, jnp.where(is_hold, hold_fade[:, None] * hold_torque, 0.0))
    # The helper never pulls a box that is far from its reference
    far = jnp.where(is_rise[:, 0], jnp.sqrt(jnp.sum((ref - box_pos) ** 2, -1)), jnp.sqrt(jnp.sum((carry - box_pos) ** 2, -1))) > 0.5
    return jnp.where(far[:, None], 0.0, jnp.concatenate([force, torque], axis=-1))


def apply_helper(spec: PickupSpec, data: Any, internal_state: Mapping[str, Any]) -> Any:
    wrench = helper_wrench(spec, data, internal_state)
    xfrc = data.xfrc_applied.at[:, spec.box_body, :].set(wrench)
    return data.replace(xfrc_applied=xfrc)


def box_push(p: PickupParams, dt: float, box_qvel: int, qvel: jax.Array, internal_state: Mapping[str, Any],
             key: jax.Array) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    n = qvel.shape[0]
    trigger_key, direction_key, size_key = jax.random.split(key, 3)
    pushed = jax.random.uniform(trigger_key, (n,)) < dt / p.box_push_interval_s
    if p.box_push_held_only:
        pushed = pushed & internal_state[PICKED_KEY] & ~internal_state[PLACED_KEY]
    direction = jax.random.normal(direction_key, (n, 3))
    direction = direction / jnp.maximum(jnp.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
    size = jax.random.uniform(size_key, (n, 1), maxval=p.box_push_max)
    dv = jnp.where(pushed[:, None], size * direction, 0.0).astype(qvel.dtype)
    qvel = qvel.at[:, box_qvel : box_qvel + 3].add(dv)
    count = internal_state.get(BOX_PUSHES_KEY, jnp.zeros((n,), dtype=jnp.int32))
    out = {BOX_PUSH_EVENT_KEY: pushed, BOX_PUSHES_KEY: (count + pushed.astype(jnp.int32)).astype(jnp.int32)}
    if p.box_push_in_eval:
        out[BOX_PUSH_DV_KEY] = dv.astype(jnp.float32)
    return qvel, out


def grip_push_fresh_state(n: int) -> Dict[str, jax.Array]:
    return {GRIP_PUSH_LEFT_KEY: jnp.zeros((n,), dtype=jnp.int32), GRIP_PUSH_FORCE_KEY: jnp.zeros((n, 3), dtype=jnp.float32),
            GRIP_PUSH_POINT_KEY: jnp.zeros((n, 3), dtype=jnp.float32), GRIP_PUSH_TARGET_KEY: jnp.zeros((n,), dtype=jnp.int32),
            GRIP_PUSHES_KEY: jnp.zeros((n,), dtype=jnp.int32)}


def grip_push_draw(p: PickupParams, dt: float, half: jax.Array, key: jax.Array) -> Dict[str, jax.Array]:
    """Draw each grip push: steps, force [N, 3] (world), point [N, 3] (box frame), target [N]."""
    n = half.shape[0]
    k_time, k_limb, k_which, k_size, k_mix, k_cos, k_phi, k_sphere, k_point = jax.random.split(key, 9)
    lo, hi = p.grip_push_duration_s
    seconds = jnp.exp(jax.random.uniform(k_time, (n,), minval=math.log(lo), maxval=math.log(hi)))
    steps = jnp.maximum(1, jnp.round(seconds / dt)).astype(jnp.int32)
    on_limb = jax.random.uniform(k_limb, (n,)) < p.grip_push_limb_share
    target = jnp.where(on_limb, jax.random.randint(k_which, (n,), 1, len(GRIP_TARGETS)), 0).astype(jnp.int32)
    u = jax.random.uniform(k_size, (n,))
    size = jnp.where(on_limb, p.grip_push_limb_force[0] + u * (p.grip_push_limb_force[1] - p.grip_push_limb_force[0]),
                     p.grip_push_box_force[0] + u * (p.grip_push_box_force[1] - p.grip_push_box_force[0]))
    # Draw the downward push direction uniformly on the cap around (0, 0, -1)
    cos_c = math.cos(math.radians(p.grip_push_down_cone_deg))
    cos_t = jax.random.uniform(k_cos, (n,), minval=cos_c, maxval=1.0)
    sin_t = jnp.sqrt(jnp.clip(1.0 - cos_t ** 2, 0.0, 1.0))
    phi = jax.random.uniform(k_phi, (n,), maxval=2.0 * math.pi)
    down = jnp.stack([sin_t * jnp.cos(phi), sin_t * jnp.sin(phi), -cos_t], axis=-1)
    sphere = jax.random.normal(k_sphere, (n, 3))
    sphere = sphere / jnp.maximum(jnp.linalg.norm(sphere, axis=-1, keepdims=True), 1e-6)
    direction = jnp.where((jax.random.uniform(k_mix, (n,)) < p.grip_push_down_share)[:, None], down, sphere)
    xy = jax.random.uniform(k_point, (n, 2), minval=-1.0, maxval=1.0) * half[:, :2]
    point = jnp.concatenate([xy, half[:, 2:3]], axis=-1)
    return {"steps": steps, "force": (size[:, None] * direction).astype(jnp.float32), "point": point.astype(jnp.float32), "target": target}


def grip_push(spec: PickupSpec, dt: float, data: Any, internal_state: Mapping[str, Any], key: jax.Array) -> Tuple[Any, Dict[str, jax.Array]]:
    p = spec.params
    n = data.qpos.shape[0]
    trigger_key, draw_key = jax.random.split(key)
    held = internal_state[PICKED_KEY] & ~internal_state[PLACED_KEY]
    left = jnp.where(held, internal_state[GRIP_PUSH_LEFT_KEY], 0)
    start = held & (left <= 0) & (jax.random.uniform(trigger_key, (n,)) < dt / p.grip_push_interval_s)
    new = grip_push_draw(p, dt, internal_state[HALF_KEY].astype(jnp.float32), draw_key)
    left = jnp.where(start, new["steps"], left)
    force = jnp.where(start[:, None], new["force"], internal_state[GRIP_PUSH_FORCE_KEY])
    point = jnp.where(start[:, None], new["point"], internal_state[GRIP_PUSH_POINT_KEY])
    target = jnp.where(start, new["target"], internal_state[GRIP_PUSH_TARGET_KEY])
    active = left > 0
    xfrc = data.xfrc_applied
    on_box = (active & (target == 0))[:, None]
    box_pos = data.qpos[:, spec.box_qpos : spec.box_qpos + 3]
    box_quat = data.qpos[:, spec.box_qpos + 3 : spec.box_qpos + 7]
    lever = box_pos + rotate(box_quat, point) - data.xipos[:, spec.box_body]
    box_force = jnp.where(on_box, force, 0.0).astype(xfrc.dtype)
    box_torque = jnp.cross(lever, force).astype(xfrc.dtype)
    xfrc = xfrc.at[:, spec.box_body, 0:3].add(box_force)
    xfrc = xfrc.at[:, spec.box_body, 3:6].add(jnp.where(on_box, box_torque, 0.0))
    for index, body in enumerate((*spec.wrists, *spec.elbows), start=1):
        if body < 0:
            continue
        on = (active & (target == index))[:, None]
        xfrc = xfrc.at[:, body, 0:3].set(jnp.where(on, force, 0.0).astype(xfrc.dtype))
        xfrc = xfrc.at[:, body, 3:6].set(0.0)
    count = internal_state[GRIP_PUSHES_KEY]
    out = {GRIP_PUSH_LEFT_KEY: jnp.maximum(left - 1, 0).astype(jnp.int32), GRIP_PUSH_FORCE_KEY: force.astype(jnp.float32),
           GRIP_PUSH_POINT_KEY: point.astype(jnp.float32), GRIP_PUSH_TARGET_KEY: target.astype(jnp.int32),
           GRIP_PUSHES_KEY: (count + start.astype(jnp.int32)).astype(jnp.int32)}
    return data.replace(xfrc_applied=xfrc), out


def start_type_mask(p: PickupParams, internal_state: Mapping[str, Any]):
    """Return a function that maps a start type to the mask of its episodes."""
    start = internal_state[START_KEY]
    if p.approach_start_probability <= 0.0 and p.knocked_pick_share <= 0.0:
        return lambda k: start == k
    apart = pick_kinds_apart(p, internal_state)
    return lambda k: (start == k) & ~apart if k == PICK else start == k


def pick_kinds_apart(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return True for the pick starts of the kinds that are counted on their own."""
    start = internal_state[START_KEY]
    apart = jnp.zeros(start.shape, dtype=bool)
    if p.approach_start_probability > 0.0:
        apart = apart | ((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_APPROACH))
    if p.knocked_pick_share > 0.0:
        apart = apart | ((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_KNOCKED))
    return apart


def pick_kinds(p: PickupParams) -> Tuple[str, ...]:
    on = (p.pick_walk_share > 0.0, p.pick_from_arrival > 0.0, p.approach_start_probability > 0.0, p.knocked_pick_share > 0.0)
    return tuple(name for name, flag in zip(PICK_KIND_NAMES, on) if flag)


def approach_spawn_share(p: PickupParams) -> float:
    """Return the share of the home starts that become approach starts."""
    others = (p.pick_start_probability + p.rise_start_probability + p.place_start_probability + p.carry_start_probability
              + p.squat_start_probability + p.squat_rise_probability + p.walk_start_probability)
    return p.approach_start_probability / max(1.0 - others, 1e-6)


def check_approach(p: PickupParams) -> None:
    if not 0.0 <= p.approach_start_probability <= 1.0:
        raise ValueError(f"pickup: approach_start_probability must be in [0, 1], not {p.approach_start_probability!r}")
    if approach_spawn_share(p) > 1.0 + 1e-6:
        raise ValueError("pickup: approach_start_probability is more than the home starts' share of the draw")
    if p.start_lp and p.start_lp_mode != "failure":
        raise ValueError("pickup: the approach curriculum combines with the adaptive draw (start_lp) only in start_lp_mode 'failure'")
    if not (0.0 < p.approach_d_min and 0.0 <= p.approach_face_gap and p.approach_d_min <= p.approach_d_init <= p.approach_d_cap):
        raise ValueError("pickup: the approach distances need 0 < approach_d_min <= approach_d_init <= approach_d_cap and "
                         "approach_face_gap >= 0")
    if p.approach_d_step <= 0.0 or p.approach_curriculum_streak < 1 or p.approach_curriculum_check_steps < 1:
        raise ValueError("pickup: approach_d_step must be > 0, approach_curriculum_streak and approach_curriculum_check_steps >= 1")
    if not 0.0 <= p.approach_platform_margin < 0.9:
        raise ValueError(f"pickup: approach_platform_margin must be in [0, 0.9) m, not {p.approach_platform_margin!r}")


def approach_range(p: PickupParams, d_max: jax.Array, half_x: jax.Array, home_d: jax.Array, flat: jax.Array,
                   platform_half_length: float) -> Tuple[jax.Array, jax.Array]:
    lo = jnp.maximum(p.approach_d_min, half_x + p.approach_face_gap)
    on_platform = p.pick_standoff + half_x + platform_half_length - p.approach_platform_margin
    cap = jnp.minimum(jnp.where(flat, home_d, on_platform), home_d)
    hi = jnp.maximum(jnp.minimum(d_max, cap), lo)
    return lo, hi


def knocked_rest(p: PickupParams, key: jax.Array, goal: jax.Array, heading: jax.Array, half: jax.Array, rest: jax.Array,
                 knocked: jax.Array, platform_half: Tuple[float, float]) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    n = goal.shape[0]
    u = jax.random.uniform(key, (n, 4))
    s_lo, s_hi = p.knocked_shift_range
    t_lo, t_hi = (math.radians(v) for v in p.knocked_turn_range)
    shift = s_lo + (s_hi - s_lo) * u[:, 0]
    direction = (u[:, 1] - 0.5) * math.pi
    turn = t_lo + (t_hi - t_lo) * u[:, 2]
    sign = jnp.where(u[:, 3] < 0.5, -1.0, 1.0)
    hx, hy = half[:, 0], half[:, 1]
    back = p.pick_standoff + p.knocked_clear
    front = platform_half[0] - p.knocked_edge_margin
    side_room = platform_half[1] - p.knocked_edge_margin
    room = 0.5 * (front - back)
    fits = hx * jnp.cos(turn) + hy * jnp.sin(turn) <= room
    norm = jnp.sqrt(hx * hx + hy * hy)
    # Largest turn whose extent hx cos t + hy sin t = norm cos(t - alpha) still fits the room
    t_fit = jnp.arctan2(hy, hx) - jnp.arccos(jnp.clip(room / jnp.maximum(norm, 1e-6), -1.0, 1.0))
    turn_final = jnp.where(fits, turn, jnp.clip(t_fit, 0.0, turn))
    ext_x = hx * jnp.cos(turn_final) + hy * jnp.sin(turn_final)
    ext_y = hx * jnp.sin(turn_final) + hy * jnp.cos(turn_final)
    along = p.pick_standoff + hx + shift * jnp.cos(direction)
    along = jnp.maximum(jnp.minimum(along, front - ext_x), back + ext_x)
    side = jnp.clip(shift * jnp.sin(direction), -(side_room - ext_y), side_room - ext_y)
    c, s_ = jnp.cos(heading), jnp.sin(heading)
    xy = goal[:, :2] + along[:, None] * jnp.stack([c, s_], axis=-1) + side[:, None] * jnp.stack([-s_, c], axis=-1)
    new = jnp.concatenate([xy, rest[:, 2:3], (rest[:, 3] + sign * turn_final)[:, None]], axis=-1)
    draw = {"shift": shift, "direction": direction, "turn": sign * turn, "turn_final": sign * turn_final}
    return jnp.where(knocked[:, None], new, rest), draw


def approach_curriculum_update(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    check = internal_state[APPROACH_CHECK_KEY] + 1
    due = check >= p.approach_curriculum_check_steps
    passed = internal_state["pickup_rate_picked_pick_approach"] > p.approach_curriculum_threshold
    streak = jnp.where(due, jnp.where(passed, internal_state[APPROACH_STREAK_KEY] + 1, 0), internal_state[APPROACH_STREAK_KEY])
    step_up = streak >= p.approach_curriculum_streak
    d_max = jnp.where(step_up, jnp.minimum(internal_state[APPROACH_DMAX_KEY] + p.approach_d_step, p.approach_d_cap),
                      internal_state[APPROACH_DMAX_KEY])
    return {APPROACH_DMAX_KEY: d_max, APPROACH_STREAK_KEY: jnp.where(step_up, 0, streak).astype(jnp.int32),
            APPROACH_CHECK_KEY: jnp.where(due, 0, check).astype(jnp.int32)}


def approach_ahead(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    start_xy = internal_state[START_POSE_KEY][:, :2]
    d0 = jnp.sqrt(jnp.sum((start_xy - internal_state[REST_KEY][:, :2]) ** 2, axis=-1))
    covered = d0 - v.reach
    return ~v.picked & (covered > internal_state[APPROACH_BUDGET_KEY] + APPROACH_SLACK)


def arrival_snapshot_ready(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    return ((internal_state[START_KEY] == SPAWN) & ~v.picked & ~internal_state[PLACED_KEY] & (v.reach <= p.reach_radius)
            & ~internal_state[ASNAP_TAKEN_KEY] & (internal_state["episode_length"] >= ASNAP_MIN_STEPS))


def start_floor(key: jax.Array, starts: jax.Array, running_starts: jax.Array, start_type: int, min_share: float,
                mask: Tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    """Turn draws into start_type while its share of the running episodes is under min_share."""
    if min_share <= 0.0:
        return starts
    if mask is not None:
        running_box, new_box = mask
        count = jnp.sum(running_box.astype(jnp.float32))
        running = jnp.sum(((running_starts == start_type) & running_box).astype(jnp.float32)) / jnp.maximum(count, 1.0)
        return jnp.where((running < min_share) & new_box, start_type, starts).astype(jnp.int32)
    running = jnp.mean((running_starts == start_type).astype(jnp.float32))
    return jnp.where(running < min_share, start_type, starts).astype(jnp.int32)


def lift_find_floors(p: PickupParams, internal_state: Mapping[str, Any]) -> Tuple[jax.Array, jax.Array]:
    """Return the lowest running shares of the squat starts and of the pick starts."""
    def short(name: str) -> jax.Array:
        rate = internal_state.get(f"pickup_rate_picked_{name}")
        rate = jnp.zeros((), jnp.float32) if rate is None else rate
        return jnp.clip(1.0 - rate / p.lift_find_target, 0.0, 1.0)
    return p.squat_min_share + p.lift_find_squat * short("squat"), p.lift_find_pick * short("pick")


def start_floor_dyn(starts: jax.Array, running_starts: jax.Array, start_type: int, min_share: jax.Array) -> jax.Array:
    running = jnp.mean((running_starts == start_type).astype(jnp.float32))
    return jnp.where(running < min_share, start_type, starts).astype(jnp.int32)


# Same string as curriculum.DIFFICULTY_KEY
FADE_LEVEL_KEY = "difficulty"


def start_fade(p: PickupParams, level: jax.Array) -> jax.Array | None:
    """Return each environment's factor on the non-home start shares, or None when off."""
    if p.start_fade_level <= 0.0:
        return None
    return jnp.clip(1.0 - jnp.asarray(level, jnp.float32) / p.start_fade_level, 0.0, 1.0)


def check_start_fade(p: PickupParams) -> None:
    if not 0.0 < p.start_fade_level <= 1.0:
        raise ValueError(f"pickup: start_fade_level must be 0 (off) or in (0, 1], not {p.start_fade_level!r}")
    if p.start_lp or p.approach_start_probability > 0.0 or p.lift_find_squat > 0.0 or p.lift_find_pick > 0.0:
        raise ValueError("pickup: the start fade (start_fade_level) does not combine with start_lp, the approach starts or the "
                         "lift-finding floors (lift_find_squat / lift_find_pick)")


def start_floor_faded(key: jax.Array, starts: jax.Array, running_starts: jax.Array, start_type: int, min_share: float,
                      fade: jax.Array, mask: Tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    if min_share <= 0.0:
        return starts
    if mask is not None:
        running_box, new_box = mask
        count = jnp.sum(running_box.astype(jnp.float32))
        running = jnp.sum(((running_starts == start_type) & running_box).astype(jnp.float32)) / jnp.maximum(count, 1.0)
        u = jax.random.uniform(key, fade.shape)
        weight = new_box.astype(jnp.float32)
        mean_fade = jnp.sum(fade * weight) / jnp.maximum(jnp.sum(weight), 1.0)
        turn = (running < min_share * mean_fade) & (u < fade) & new_box
        return jnp.where(turn, start_type, starts).astype(jnp.int32)
    running = jnp.mean((running_starts == start_type).astype(jnp.float32))
    u = jax.random.uniform(key, fade.shape)
    turn = (running < min_share * jnp.mean(fade)) & (u < fade)
    return jnp.where(turn, start_type, starts).astype(jnp.int32)


def place_ceiling(p: PickupParams, key: jax.Array, starts: jax.Array, running_starts: jax.Array) -> jax.Array:
    """Redraw place starts while their share of the running episodes is at place_max_share."""
    if p.place_max_share <= 0.0 or p.place_start_probability <= 0.0:
        return starts
    running = jnp.mean((running_starts == PLACE).astype(jnp.float32))
    blocked = (starts == PLACE) & (running >= p.place_max_share)
    keep = 1.0 / max(1.0 - p.place_start_probability, 1e-6)
    others = dataclasses.replace(p, place_start_probability=0.0, pick_start_probability=p.pick_start_probability * keep,
                                 rise_start_probability=p.rise_start_probability * keep, carry_start_probability=p.carry_start_probability * keep,
                                 squat_start_probability=p.squat_start_probability * keep, squat_rise_probability=p.squat_rise_probability * keep,
                                 walk_start_probability=p.walk_start_probability * keep)
    redraw = draw_starts(others, key, jnp.zeros_like(blocked), allowed=True)
    return jnp.where(blocked, redraw, starts).astype(jnp.int32)


def spawn_floor(p: PickupParams, key: jax.Array, starts: jax.Array, running_starts: jax.Array,
                mask: Tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    return start_floor(key, starts, running_starts, SPAWN, p.spawn_min_share, mask)


# Adaptive start mix (prefix lp): the success rates of a start type set how often it is drawn

LP_TYPES = (SPAWN, CARRY, PICK, RISE, PLACE, SQUAT, SQUAT_RISE, WALK, SETDOWN)
LP_SUCCESS = {SPAWN: "placed", CARRY: "placed", PICK: "picked", RISE: "picked", PLACE: "placed", SQUAT: "picked", SQUAT_RISE: "picked",
              WALK: "placed", SETDOWN: "placed"}
LP_FAST_KEY, LP_SLOW_KEY, LP_COUNT_KEY = "pickup_lp_fast", "pickup_lp_slow", "pickup_lp_count"
LP_SPAWN_PICKED = "spawn_picked"
# The approach starts get a type index of their own past START_TYPES
LP_APPROACH = len(START_TYPES)
LP_NAMES = {**dict(enumerate(START_TYPES)), LP_APPROACH: "approach"}
LP_SUCCESS[LP_APPROACH] = "picked"
LP_BAND = "band"
# Same string as curriculum.BAND_KEY
BAND_STATE_KEY = "corridor_band"


def lp_approach_on(p: PickupParams) -> bool:
    return bool(p.start_lp) and p.start_lp_mode == "failure" and p.approach_start_probability > 0.0


def lp_base_mix(p: PickupParams) -> Dict[int, float]:
    sd = p.setdown_from_lift
    mix = {CARRY: p.carry_start_probability, PICK: p.pick_start_probability, RISE: p.rise_start_probability,
           PLACE: p.place_start_probability * (1.0 - sd), SQUAT: p.squat_start_probability, SQUAT_RISE: p.squat_rise_probability,
           WALK: p.walk_start_probability, SETDOWN: p.place_start_probability * sd}
    if lp_approach_on(p):
        mix[LP_APPROACH] = p.approach_start_probability
    return {SPAWN: max(1.0 - sum(mix.values()), 0.0), **mix}


def lp_types(p: PickupParams) -> Tuple[int, ...]:
    """Return the start types of the adaptive mix, the home start first."""
    mix = lp_base_mix(p)
    order = (SPAWN, LP_APPROACH, *LP_TYPES[1:]) if LP_APPROACH in mix else LP_TYPES
    return tuple(k for k in order if k == SPAWN or mix[k] > 0.0)


def lp_signals(p: PickupParams) -> Tuple[Tuple[int, str, str], ...]:
    return (*((k, LP_SUCCESS[k], LP_NAMES[k]) for k in lp_types(p)), (SPAWN, "picked", LP_SPAWN_PICKED))


def lp_state_keys(p: PickupParams) -> Tuple[str, ...]:
    names = [name for _, _, name in lp_signals(p)]
    band = (f"{LP_FAST_KEY}_{LP_BAND}", f"{LP_COUNT_KEY}_{LP_BAND}") if p.start_lp_band else ()
    return (*(f"{key}_{name}" for key in (LP_FAST_KEY, LP_SLOW_KEY) for name in names),
            *(f"{LP_COUNT_KEY}_{LP_NAMES[k]}" for k in lp_types(p)), *band)


def lp_bounds(p: PickupParams) -> np.ndarray:
    mix = lp_base_mix(p)
    lower = [max(p.start_lp_floor, p.start_lp_floor_base * mix[k]) for k in lp_types(p)]
    return np.asarray([max(v, p.start_lp_min_home) if k == SPAWN else v for k, v in zip(lp_types(p), lower)], dtype=np.float32)


def check_start_lp(p: PickupParams) -> None:
    if p.start_lp_mode not in ("progress", "frontier", "failure"):
        raise ValueError(f"pickup: start_lp_mode must be 'progress', 'frontier' or 'failure', not {p.start_lp_mode!r}")
    if p.start_lp_band and p.start_lp_mode != "failure":
        raise ValueError("pickup: start_lp_band (the level band's share by its failure rate) needs start_lp_mode 'failure'")
    if p.start_lp_band and not 0.0 <= p.start_lp_band_floor <= 1.0:
        raise ValueError(f"pickup: start_lp_band_floor must be in [0, 1], not {p.start_lp_band_floor!r}")
    if not 1.0 < p.start_lp_tau_fast < p.start_lp_tau_slow:
        raise ValueError(f"pickup: start_lp needs 1 < start_lp_tau_fast < start_lp_tau_slow, not {p.start_lp_tau_fast!r}, {p.start_lp_tau_slow!r}")
    if p.start_lp_base_weight <= 0.0:
        raise ValueError(f"pickup: start_lp_base_weight must be > 0 (the draw while every weight is 0), not {p.start_lp_base_weight!r}")
    if sum(v for k, v in lp_base_mix(p).items() if k != SPAWN) > 1.0 + 1e-6:
        raise ValueError("pickup: the start probabilities add up to more than 1")
    if (p.start_lp_floor < 0.0 or not 0.0 <= p.start_lp_floor_base <= 1.0 or not 0.0 <= p.start_lp_min_home <= 1.0
            or float(np.sum(lp_bounds(p))) > 1.0 + 1e-6):
        raise ValueError(f"pickup: start_lp's least shares must fit in 1 (floor {p.start_lp_floor!r} and {p.start_lp_floor_base!r} of "
                         f"the base share for {len(lp_types(p))} types, home {p.start_lp_min_home!r})")


def lp_update(p: PickupParams, internal_state: Mapping[str, Any], done: jax.Array) -> Dict[str, jax.Array]:
    start = internal_state[START_KEY]
    outcomes = {"picked": lifted_once(internal_state), "placed": internal_state[PLACED_KEY]}
    out = {}
    typed = start_type_mask(p, internal_state) if lp_approach_on(p) else (lambda k: start == k)
    approach = ((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_APPROACH)) if lp_approach_on(p) else None
    for k, outcome, name in lp_signals(p):
        mask = (done & (approach if k == LP_APPROACH else typed(k))).astype(jnp.float32)
        count = jnp.sum(mask)
        mean = jnp.sum(mask * outcomes[outcome].astype(jnp.float32)) / jnp.maximum(count, 1.0)
        for key, tau in ((LP_FAST_KEY, p.start_lp_tau_fast), (LP_SLOW_KEY, p.start_lp_tau_slow)):
            old = internal_state[f"{key}_{name}"]
            # Weight of count episodes in the moving average, 1 - (1 - 1/tau)^count
            weight = -jnp.expm1(count * math.log1p(-1.0 / tau))
            out[f"{key}_{name}"] = old + weight * (mean - old)
        if name == LP_NAMES[k]:
            out[f"{LP_COUNT_KEY}_{name}"] = internal_state[f"{LP_COUNT_KEY}_{name}"] + count
    if p.start_lp_band and BAND_STATE_KEY in internal_state:
        mask = (done & (start == SPAWN) & internal_state[BAND_STATE_KEY]).astype(jnp.float32)
        count = jnp.sum(mask)
        mean = jnp.sum(mask * outcomes["placed"].astype(jnp.float32)) / jnp.maximum(count, 1.0)
        weight = -jnp.expm1(count * math.log1p(-1.0 / p.start_lp_tau_fast))
        old = internal_state[f"{LP_FAST_KEY}_{LP_BAND}"]
        out[f"{LP_FAST_KEY}_{LP_BAND}"] = old + weight * (mean - old)
        out[f"{LP_COUNT_KEY}_{LP_BAND}"] = internal_state[f"{LP_COUNT_KEY}_{LP_BAND}"] + count
    return out


def lp_band_probability(p: PickupParams, internal_state: Mapping[str, Any], band_probability: float) -> jax.Array:
    n = internal_state[f"{LP_COUNT_KEY}_{LP_BAND}"]
    seen = -jnp.expm1(n * math.log1p(-1.0 / p.start_lp_tau_fast))
    rate = jnp.where(n > 0, jnp.clip(internal_state[f"{LP_FAST_KEY}_{LP_BAND}"] / jnp.maximum(seen, 1e-12), 0.0, 1.0), 0.0)
    return band_probability * jnp.clip(1.0 - rate, p.start_lp_band_floor, 1.0)


def lp_rates(p: PickupParams, internal_state: Mapping[str, Any]) -> Tuple[jax.Array, jax.Array]:
    """Return the bias-corrected fast and slow success rates of the signals."""
    fast, slow = [], []
    for k, _, name in lp_signals(p):
        n = internal_state[f"{LP_COUNT_KEY}_{LP_NAMES[k]}"]
        for key, tau, rates in ((LP_FAST_KEY, p.start_lp_tau_fast, fast), (LP_SLOW_KEY, p.start_lp_tau_slow, slow)):
            seen = -jnp.expm1(n * math.log1p(-1.0 / tau))
            rates.append(jnp.where(n > 0, jnp.clip(internal_state[f"{key}_{name}"] / jnp.maximum(seen, 1e-12), 0.0, 1.0), 0.0))
    return jnp.stack(fast), jnp.stack(slow)


def lp_type_weights(p: PickupParams, fast: jax.Array, slow: jax.Array) -> jax.Array:
    """Return the weight of each start type. The home start takes the larger of its two signals."""
    if p.start_lp_mode == "failure":
        w = 1.0 - fast
    else:
        w = jnp.abs(fast - slow) if p.start_lp_mode == "progress" else fast * (1.0 - fast)
    return w[:-1].at[0].max(w[-1])


def fill_bounds(q: jax.Array, lower: jax.Array) -> jax.Array:
    """Raise each share of q to its bound lower and scale the others so that the sum stays 1."""
    held = jnp.zeros(q.shape, dtype=bool)
    out = q
    for _ in range(q.shape[0]):
        room = 1.0 - jnp.sum(jnp.where(held, lower, 0.0))
        free = jnp.sum(jnp.where(held, 0.0, q))
        out = jnp.where(held, lower, q * room / jnp.maximum(free, 1e-12))
        held = held | (out < lower)
    return out


def lp_mix(p: PickupParams, weights: jax.Array) -> jax.Array:
    mix = lp_base_mix(p)
    base = jnp.asarray([mix[k] for k in lp_types(p)], dtype=jnp.float32)
    v = weights + p.start_lp_base_weight * base / jnp.sum(base)
    return fill_bounds(v / jnp.sum(v), jnp.asarray(lp_bounds(p)))


def lp_weights(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array:
    return lp_type_weights(p, *lp_rates(p, internal_state))


def lp_shares(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array:
    return lp_mix(p, lp_weights(p, internal_state))


def draw_starts(p: PickupParams, key: jax.Array, started_backward: jax.Array, allowed: bool, shares: jax.Array | None = None,
                fade: jax.Array | None = None) -> jax.Array:
    """Draw the start type of each environment. A backward start is a carry start."""
    n = started_backward.shape[0]
    u = jax.random.uniform(key, (n,))
    if not allowed:
        other = jnp.full((n,), SPAWN, dtype=jnp.int32)
    elif shares is not None:
        if fade is not None:
            raise ValueError("pickup: the start fade (start_fade_level) does not combine with the adaptive draw (start_lp)")
        edges = jnp.cumsum(shares)
        other = jnp.asarray(lp_types(p), dtype=jnp.int32)[jnp.sum(u[:, None] >= edges[None, :-1], axis=1)]
    else:
        a = p.pick_start_probability
        b = a + p.rise_start_probability
        c = b + p.place_start_probability
        d = c + p.carry_start_probability
        e = d + p.squat_start_probability
        f = e + p.squat_rise_probability
        g = f + p.walk_start_probability
        if g > 1.0 + 1e-6:
            raise ValueError(f"pickup: the start probabilities add up to {g} > 1")
        if fade is not None:
            # Scale every edge by the fade factor so that the home start takes the rest
            a, b, c, d, e, f, g = (edge * fade for edge in (a, b, c, d, e, f, g))
        other = jnp.where(u < a, PICK, jnp.where(u < b, RISE, jnp.where(u < c, PLACE, jnp.where(u < d, CARRY, jnp.where(
            u < e, SQUAT, jnp.where(u < f, SQUAT_RISE, jnp.where(u < g, WALK, SPAWN))))))).astype(jnp.int32)
    return jnp.where(started_backward, CARRY, other).astype(jnp.int32)


def reset_layout(spec: PickupSpec, goal: jax.Array, home: jax.Array, heading: jax.Array, half: jax.Array) -> Dict[str, jax.Array]:
    """Return the box rest pose and the place target of the episode in the world frame."""
    p = spec.params
    c, s = jnp.cos(heading), jnp.sin(heading)
    along = p.pick_standoff + half[:, 0]
    box_xy = goal[:, :2] + along[:, None] * jnp.stack([c, s], axis=-1)
    box_centre = jnp.concatenate([box_xy, (SETDOWN_FLOOR_Z + half[:, 2])[:, None]], axis=-1)
    if getattr(p, "home_backward", False):
        place_xy = home[:, :2] + p.place_distance * jnp.stack([c, s], axis=-1)
    else:
        place_xy = home[:, :2] - p.place_distance * jnp.stack([c, s], axis=-1)
    floor = jnp.full((place_xy.shape[0],), SETDOWN_FLOOR_Z, dtype=place_xy.dtype)
    target = jnp.concatenate([place_xy, floor[:, None]], axis=-1)
    return {REST_KEY: jnp.concatenate([box_centre, heading[:, None]], axis=-1), TARGET_KEY: target, SUPPORT_KEY: floor}


def home_facing_turn(p: PickupParams) -> float:
    return 0.0 if p.home_backward else math.pi


def walk_start_motion(p: PickupParams, lin_vel_yaw: jax.Array, yaw_rate: jax.Array, joint_vel: jax.Array
                      ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    if not p.home_backward:
        return lin_vel_yaw, yaw_rate, joint_vel
    return -lin_vel_yaw, -yaw_rate, -joint_vel


def start_half_turn(p: PickupParams, at_home: jax.Array, turned_carry: jax.Array, partial_carry: jax.Array,
                    u_partial: jax.Array) -> jax.Array:
    """Return half the yaw (rad) by which the reset turns a start from the spawn heading."""
    if p.home_backward:
        return jnp.zeros_like(u_partial)
    return jnp.where(at_home | turned_carry, 0.5 * jnp.pi, jnp.where(partial_carry, 0.5 * jnp.pi * u_partial, 0.0))


FIT_MARGIN = 0.03  # box to mat edge (m)
FIT_STAND_ROOM = 0.25  # stand point to mat edge (m)


def _mat_frame(point_xy: jax.Array, centre_xy: jax.Array, yaw: jax.Array) -> jax.Array:
    """Return point_xy in the mat frame, with x along the depth of the mat."""
    d = point_xy - centre_xy
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=-1)


def fit_to_mats(layout: Mapping[str, jax.Array], goal: jax.Array, heading: jax.Array, half: jax.Array,
                far_mat: Tuple[jax.Array, jax.Array, jax.Array], start_mat: Tuple[jax.Array, jax.Array, jax.Array],
                backward: bool = False) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array, jax.Array]:
    c, s = jnp.cos(heading), jnp.sin(heading)
    ahead = jnp.stack([c, s], axis=-1)
    rest, target = layout[REST_KEY], layout[TARGET_KEY]

    # Half extent of the box along the mat's x
    def extent(mat_yaw):
        dpsi = heading - mat_yaw
        return half[:, 0] * jnp.abs(jnp.cos(dpsi)) + half[:, 1] * jnp.abs(jnp.sin(dpsi))

    far_c, far_h, far_yaw = far_mat
    cos_far = jnp.maximum(jnp.cos(heading - far_yaw), 0.5)
    box_u = _mat_frame(rest[:, :2], far_c[:, :2], far_yaw)[:, 0]
    over = jnp.maximum(box_u + extent(far_yaw) - (far_h[:, 0] - FIT_MARGIN), 0.0)
    goal_u = _mat_frame(goal[:, :2], far_c[:, :2], far_yaw)[:, 0]
    room = jnp.maximum(goal_u - (-far_h[:, 0] + FIT_STAND_ROOM), 0.0)
    far_shift = jnp.minimum(over, room) / cos_far
    move = jnp.concatenate([-far_shift[:, None] * ahead, jnp.zeros_like(far_shift)[:, None]], axis=-1)
    rest = rest.at[:, :3].add(move)
    goal = goal + move

    start_c, start_h, start_yaw = start_mat
    cos_start = jnp.maximum(jnp.cos(heading - start_yaw), 0.5)
    target_u = _mat_frame(target[:, :2], start_c[:, :2], start_yaw)[:, 0]
    if backward:
        beyond = jnp.maximum((target_u + extent(start_yaw)) - (start_h[:, 0] - FIT_MARGIN), 0.0)
        target_shift = beyond / cos_start
        target = target - jnp.concatenate([target_shift[:, None] * ahead, jnp.zeros_like(target_shift)[:, None]], axis=-1)
        return {**layout, REST_KEY: rest, TARGET_KEY: target}, goal, far_shift, target_shift
    under = jnp.maximum((-start_h[:, 0] + FIT_MARGIN) - (target_u - extent(start_yaw)), 0.0)
    target_shift = under / cos_start
    target = target + jnp.concatenate([target_shift[:, None] * ahead, jnp.zeros_like(target_shift)[:, None]], axis=-1)
    return {**layout, REST_KEY: rest, TARGET_KEY: target}, goal, far_shift, target_shift


def carried_pose(spec: PickupSpec, root_pos: jax.Array, root_quat_wxyz: jax.Array, torso_from_root: jax.Array, half: jax.Array
                 ) -> Tuple[jax.Array, jax.Array]:
    torso = root_pos + rotate(root_quat_wxyz, jnp.broadcast_to(torso_from_root, root_pos.shape))
    return torso + rotate(root_quat_wxyz, spec.carry_centre_local(half)), root_quat_wxyz


def torso_from_root(mj_model: mujoco.MjModel, spec: PickupSpec, default_joint_angles: Mapping[str, float]) -> np.ndarray:
    from forget_me_not.environments.jax.carry_box import _torso_from_root

    return np.asarray(_torso_from_root(mj_model, spec.torso, default_joint_angles), dtype=np.float32)


def log_terms(spec: PickupSpec, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    f = lambda key: jnp.mean(internal_state[key].astype(jnp.float32))
    start = internal_state[START_KEY]
    out = {"pickup_picked": f(PICKED_KEY), "pickup_placed": f(PLACED_KEY), "pickup_mass": f(MASS_KEY)}
    if spec.params.start_fade_level > 0.0 and FADE_LEVEL_KEY in internal_state:
        out["pickup_start_fade"] = jnp.mean(start_fade(spec.params, internal_state[FADE_LEVEL_KEY]))
    names = start_names(spec.params)
    typed = start_type_mask(spec.params, internal_state)
    for k, name in enumerate(names):
        mask = typed(k).astype(jnp.float32)
        count = jnp.maximum(jnp.sum(mask), 1.0)
        out[f"pickup_start_{name}"] = jnp.mean(mask)
        out[f"pickup_picked_{name}"] = jnp.sum(mask * internal_state[PICKED_KEY]) / count
        out[f"pickup_placed_{name}"] = jnp.sum(mask * internal_state[PLACED_KEY]) / count
    for key in RATE_KEYS:
        for name in names:
            if f"{key}_{name}" in internal_state:
                out[f"{key}_{name}"] = internal_state[f"{key}_{name}"]
    if spec.params.lift_find_squat > 0.0 or spec.params.lift_find_pick > 0.0:
        out["pickup_lift_find_squat"], out["pickup_lift_find_pick"] = lift_find_floors(spec.params, internal_state)
    for key in LAND_STATS:
        if key in internal_state:
            out[key] = internal_state[key]
    if PLACE_FOOT_MEAN_KEY in internal_state:
        out[PLACE_FOOT_LOG] = internal_state[PLACE_FOOT_MEAN_KEY]
    if spec.params.place_stand_gate and PSG_OPEN_KEY in internal_state:
        from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415

        at_home = (internal_state[commands_module.PHASE_KEY] == 3).astype(jnp.float32)
        out["pickup_place_stand_open"] = (jnp.sum(at_home * internal_state[PSG_OPEN_KEY].astype(jnp.float32))
                                          / jnp.maximum(jnp.sum(at_home), 1.0))
        out.update({key: internal_state[key] for key in PSG_STATS if key in internal_state})
    for kind, name in enumerate(PICK_KIND_NAMES, start=1):
        if name not in pick_kinds(spec.params):
            continue
        mask = ((start == PICK) & (internal_state[PICK_KIND_KEY] == kind)).astype(jnp.float32)
        out[f"pickup_start_{name}"] = jnp.mean(mask)
        for key in RATE_KEYS:
            out[f"{key}_{name}"] = internal_state[f"{key}_{name}"]
    if ASNAP_VALID_KEY in internal_state:
        out["pickup_asnap_valid"] = f(ASNAP_VALID_KEY)
    if spec.params.level_success_home:
        for what in ("homebox", "placed"):
            for lvl in range(LEVEL_BINS):
                key = f"pickup_rate_{what}_lvl{lvl}"
                if key in internal_state:
                    out[key] = internal_state[key]
    if SQUAT_DMIN_KEY in internal_state:
        out["pickup_squat_dmin"] = internal_state[SQUAT_DMIN_KEY]
    if WB_LEVEL_KEY in internal_state:
        out["pickup_wb_level"] = internal_state[WB_LEVEL_KEY]
    if APPROACH_DMAX_KEY in internal_state:
        approach = ((start == PICK) & (internal_state[PICK_KIND_KEY] == PICK_APPROACH)).astype(jnp.float32)
        out["pickup_approach_dmax"] = internal_state[APPROACH_DMAX_KEY]
        out["pickup_approach_streak"] = internal_state[APPROACH_STREAK_KEY].astype(jnp.float32)
        out["pickup_approach_d"] = jnp.sum(approach * internal_state[APPROACH_D_KEY]) / jnp.maximum(jnp.sum(approach), 1.0)
    if spec.params.start_lp:
        weights = lp_weights(spec.params, internal_state)
        shares = lp_mix(spec.params, weights)
        for i, k in enumerate(lp_types(spec.params)):
            out[f"pickup_lp_share_{LP_NAMES[k]}"] = shares[i]
            out[f"pickup_lp_weight_{LP_NAMES[k]}"] = weights[i]
    if spec.params.setdown_from_lift > 0.0:
        setdown = (start == SETDOWN).astype(jnp.float32)
        out["pickup_setdown_h"] = setdown_frontier(spec.params, internal_state)
        out["pickup_setdown_start_h"] = jnp.sum(setdown * internal_state[SETDOWN_START_H_KEY]) / jnp.maximum(jnp.sum(setdown), 1.0)
        out["pickup_lsnap_valid"] = f(LSNAP_VALID_KEY)
    if PLACE_PAY_KEY in internal_state:
        placed_f = internal_state[PLACED_KEY].astype(jnp.float32)
        out["pickup_place_pay"] = jnp.sum(placed_f * internal_state[PLACE_PAY_KEY]) / jnp.maximum(jnp.sum(placed_f), 1.0)
    if DROPS_KEY in internal_state:
        out["pickup_drop_events"] = f(DROP_EVENT_KEY)
        out["pickup_repick_events"] = f(REPICK_EVENT_KEY)
        out["pickup_down"] = f(DOWN_KEY)
        out["pickup_dropped_once"] = jnp.mean((internal_state[DROPS_KEY] > 0).astype(jnp.float32))
    if REARMS_KEY in internal_state:
        out["pickup_knock_events"] = f(KNOCK_EVENT_KEY)
        out["pickup_rearm_events"] = f(REARM_EVENT_KEY)
        out["pickup_knock_capped_events"] = jnp.mean((internal_state[KNOCK_EVENT_KEY] & ~internal_state[REARM_EVENT_KEY]).astype(jnp.float32))
        out["pickup_rearms"] = f(REARMS_KEY)
        out["pickup_rearmed_once"] = jnp.mean((internal_state[REARMS_KEY] > 0).astype(jnp.float32))
        for key in KNOCK_RATE_KEYS:
            if key in internal_state:
                out[key] = internal_state[key]
    if BOX_PUSHES_KEY in internal_state:
        out["box_pushes"] = f(BOX_PUSHES_KEY)
        out["box_push_events"] = f(BOX_PUSH_EVENT_KEY)
    if GRIP_PUSHES_KEY in internal_state:
        out["grip_pushes"] = f(GRIP_PUSHES_KEY)
        out["grip_push_active"] = jnp.mean((internal_state[GRIP_PUSH_LEFT_KEY] > 0).astype(jnp.float32))
    if LEVEL_KEY in internal_state:
        out["pickup_level"] = jnp.mean(internal_state[LEVEL_KEY])
        out["pickup_level_max"] = jnp.max(internal_state[LEVEL_KEY])
    if KEEP_CLEAR_KEY in internal_state:
        factor = internal_state[KEEP_CLEAR_KEY]
        out["pickup_keep_clear"] = jnp.mean(factor)
        out["pickup_keep_clear_cut"] = jnp.mean((factor < 0.9).astype(jnp.float32))
    if gait_quality_module.GQ_PARTS_KEY in internal_state:
        out.update(gait_quality_module.log_terms(internal_state[gait_quality_module.GQ_PARTS_KEY],
                                                 internal_state[gait_quality_module.GQ_MASK_KEY]))
    if ATD_PAY_KEY in internal_state:
        legs = internal_state[ATD_LEGS_KEY].astype(jnp.float32)
        parts = internal_state[ATD_PARTS_KEY]
        for i, leg in enumerate(("out", "home")):
            m = legs[:, i]
            out[f"pickup_atd_pay_{leg}"] = jnp.sum(internal_state[ATD_PAY_KEY] * m) / jnp.maximum(jnp.sum(m), 1.0)
            out[f"pickup_atd_touch_{leg}"] = jnp.sum(parts[:, 0] * m) / jnp.maximum(jnp.sum(m), 1.0)
            out[f"pickup_atd_alt_{leg}"] = jnp.sum(parts[:, 1] * m) / jnp.maximum(jnp.sum(m), 1.0)
    if AS_AGE_KEY in internal_state:
        legs = internal_state[AS_LEGS_KEY].astype(jnp.float32)
        open_ = (internal_state[AS_AGE_KEY] <= spec.params.alt_step_window_s).astype(jnp.float32)
        changed = internal_state[AS_CHANGED_KEY].astype(jnp.float32)
        for i, leg in enumerate(("out", "home")):
            m = legs[:, i]
            out[f"pickup_as_open_{leg}"] = jnp.sum(open_ * m) / jnp.maximum(jnp.sum(m), 1.0)
            out[f"pickup_as_change_{leg}"] = jnp.sum(changed * m) / jnp.maximum(jnp.sum(m), 1.0)
        if AS_LAST_D_KEY in internal_state:
            last_d = internal_state[AS_LAST_D_KEY]
            for i, leg in enumerate(("out", "home")):
                m = legs[:, i] * (last_d > 0.0).astype(jnp.float32)
                out[f"pickup_as_stance_s_{leg}"] = jnp.sum(last_d * m) / jnp.maximum(jnp.sum(m), 1.0)
    if time_neutral_module.TN_DONE_KEY in internal_state:
        out.update(time_neutral_module.log_terms(internal_state))
    if gait_quality_module.GS_SUM_KEY in internal_state:
        g = gait_score_factor(spec.params, internal_state)
        walked = (internal_state[gait_quality_module.GS_COUNT_KEY] >= 50.0).astype(jnp.float32)
        out["pickup_gs_factor"] = jnp.mean(g)
        out["pickup_gs_factor_walked"] = jnp.sum(walked * g) / jnp.maximum(jnp.sum(walked), 1.0)
        out["pickup_gs_walked_share"] = jnp.mean(walked)
    if UNLOAD_EMA_KEY in internal_state:
        out.update(unload_log_terms(internal_state))
    if MASS_BOUND_KEY in internal_state:
        out.update(mass_bound_log_terms(internal_state))
    if MASS_BOUND_CARRY_KEY in internal_state:
        out["pickup_mass_bound_carried"] = jnp.mean((internal_state[MASS_BOUND_CARRY_KEY] >= mass_bound_steps(spec.params)).astype(jnp.float32))
    return out


def gait_score_factor(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array:
    return gait_quality_module.score_factor(internal_state[gait_quality_module.GS_SUM_KEY], internal_state[gait_quality_module.GS_COUNT_KEY],
                                            p.gs_prior_steps, p.gq_floor, p.gs_floor)


def _pv(view: Any) -> PickupView:
    box = getattr(view, "box", None)
    if not isinstance(box, PickupView):
        raise ValueError("a pickup term needs the physical box (the corridor command's pickup_box, envs/jax/pickup.py)")
    return box


# Params of the active spec, set by activate()
_ACTIVE: Dict[str, PickupParams] = {}


def activate(params: PickupParams, dof_names: list | None = None) -> None:
    _ACTIVE["params"] = params
    if dof_names is not None:
        _ACTIVE["dof_names"] = list(dof_names)


def _p() -> PickupParams:
    if "params" not in _ACTIVE:
        raise ValueError("pickup terms: no physical box spec was built (env.py calls pickup.activate)")
    return _ACTIVE["params"]


def home_fade(p: PickupParams, internal_state: Mapping[str, Any], placed: jax.Array) -> jax.Array | float:
    """Return the factor that falls from 1 to 0 over home_fade_steps in the set-down zone."""
    steps = internal_state.get(SETDOWN_ZONE_STEPS_KEY)
    if p.home_fade_steps <= 0 or steps is None:
        return 1.0
    fade = jnp.clip(1.0 - steps.astype(jnp.float32) / float(p.home_fade_steps), 0.0, 1.0)
    return jnp.where(internal_state[SETDOWN_ZONE_KEY] & ~placed, fade, 1.0)


def once_names(p: PickupParams) -> Tuple[str, ...]:
    if p.once_pay_s <= 0.0:
        return ()
    return tuple(f"pk_{t.strip()}" for t in p.once_terms.split(",") if t.strip())


def once_pay(p: PickupParams, internal_state: Mapping[str, Any], name: str, value: jax.Array) -> jax.Array:
    """Pay a once term only for the gain of its value over its best value of the episode."""
    if name not in once_names(p):
        return value
    fresh = _once_fresh(internal_state, name)
    value = once_grip_value(p, internal_state, name, value)
    gain = jnp.where(fresh, 0.0, jnp.maximum(value - internal_state[ONCE_KEYS[name]], 0.0))
    return p.once_pay_s * gain / PROGRESS_DT


def _once_fresh(internal_state: Mapping[str, Any], name: str) -> jax.Array:
    t = internal_state[HELPER_T_KEY]
    return t <= 1 if name == UNLOAD_TERM else t == 0


def once_grip_value(p: PickupParams, internal_state: Mapping[str, Any], name: str, value: jax.Array) -> jax.Array:
    if not p.once_pay_grip:
        return value
    held = internal_state[PICKED_KEY].astype(bool) & (internal_state[HELPER_T_KEY] > 0)
    return jnp.where(held, internal_state[ONCE_KEYS[name]], value)


def once_update(terms: Any, task: Any, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    p = _p()
    names = once_names(p)
    out = {}
    if not names:
        return out
    fresh_all = internal_state[HELPER_T_KEY] == 0
    for term in terms:
        if term.name in names:
            fresh = _once_fresh(internal_state, term.name) if term.name == UNLOAD_TERM else fresh_all
            value = once_grip_value(p, internal_state, term.name, ONCE_VALUES[term.name](task, internal_state, **term.params))
            out[ONCE_KEYS[term.name]] = jnp.where(fresh, value, jnp.maximum(internal_state[ONCE_KEYS[term.name]], value)).astype(jnp.float32)
            if p.knock_rearm and term.name in ONCE_LAST_KEYS:
                out[ONCE_LAST_KEYS[term.name]] = jnp.asarray(value, dtype=jnp.float32)
    missing = set(names) - {term.name for term in terms}
    if missing:
        raise ValueError(f"pickup.once_terms: {sorted(missing)} are not reward terms of this config")
    return out


# Reward terms: fn(task, internal_state, **params) returns one value per environment
def _reach_level(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.15, sigma_near: float = 0.0, near_share: float = 0.5,
                 carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0) -> jax.Array:
    v = _pv(task)
    return (reach_value(_p(), v, sigma, sigma_near, near_share) * home_fade(_p(), internal_state, v.placed)
            * carry_factor(v, carry, after_pick, after_pick_s, internal_state) * pick_lump_factor(_p(), internal_state, v))


def pk_reach(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.15, sigma_near: float = 0.0, near_share: float = 0.5,
             carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0) -> jax.Array:
    value = _reach_level(task, internal_state, sigma, sigma_near, near_share, carry, after_pick, after_pick_s)
    return once_pay(_p(), internal_state, "pk_reach", value)


def pk_reach_shaping(task: Any, internal_state: Mapping[str, Any], gamma: float = 0.99, dt: float = 0.02) -> jax.Array:
    p = _p()
    if not p.reach_shaping:
        raise ValueError("pk_reach_shaping needs pickup.reach_shaping (the potential carried across steps)")
    v = _pv(task)
    phi = reach_potential(p, v)
    paying = internal_state[REACH_ZONE_KEY] & ~v.picked & ~internal_state[REACH_TERMINAL_KEY]
    return jnp.where(paying, (gamma * phi - internal_state[REACH_POTENTIAL_KEY]) / dt, 0.0)


# Upright squat of the set-down starts: deep thigh and shin pitch (rad), root drop per depth (m)
SETDOWN_THIGH_DEEP, SETDOWN_SHIN_DEEP = -1.45, 0.95
SETDOWN_DEPTHS = tuple(round(0.1 * i, 1) for i in range(11))
SETDOWN_ROOT_DROP = (0.0, -0.0205, -0.046, -0.0761, -0.1106, -0.149, -0.1911, -0.2364, -0.2844, -0.3345, -0.3864)


def setdown_squat(default: jax.Array, depth: jax.Array, dof_names: Tuple[str, ...]) -> Tuple[jax.Array, jax.Array]:
    q = default
    for side in ("left", "right"):
        hp, kn, ap = (dof_names.index(f"{side}_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch"))
        thigh = (1.0 - depth) * default[:, hp] + depth * SETDOWN_THIGH_DEEP
        shin = (1.0 - depth) * (default[:, hp] + default[:, kn]) + depth * SETDOWN_SHIN_DEEP
        q = q.at[:, hp].set(thigh).at[:, kn].set(shin - thigh).at[:, ap].set(-shin)
    drop = jnp.interp(depth, jnp.asarray(SETDOWN_DEPTHS), jnp.asarray(SETDOWN_ROOT_DROP))
    return q, drop


def squat_frame_draw(spec: PickupSpec, key: jax.Array, d_min: jax.Array, n: int) -> Tuple[jax.Array, jax.Array]:
    """Draw a squat frame index by depth from U[d_min, 1] and whether the start stands."""
    alpha = np.asarray(spec.floor_frames["alpha"])
    levels = np.unique(np.round(alpha, 3))
    members = [np.flatnonzero(np.isclose(np.round(alpha, 3), lv)) for lv in levels]
    width = max(len(m) for m in members)
    table = np.stack([np.resize(m, width) for m in members]).astype(np.int32)  # [L, width]
    counts = np.asarray([len(m) for m in members], dtype=np.int32)
    k1, k2 = jax.random.split(key)
    u = jax.random.uniform(k1, (n,))
    depth = d_min + (1.0 - d_min) * u
    lvl = jnp.argmin(jnp.abs(depth[:, None] - jnp.asarray(levels)[None, :]), axis=-1)
    j = jnp.floor(jax.random.uniform(k2, (n,)) * jnp.asarray(counts)[lvl]).astype(jnp.int32)
    return jnp.asarray(table)[lvl, j], depth < 0.075


def with_level(config: Any, level: float) -> Any:
    term = config.command.setup_terms["locomotion_command"]
    pickup = dict(term.params.get("pickup") or {})
    if pickup.get("level_source") != "pickup":
        raise ValueError("pickup.with_level: the checkpoint's pick-up does not keep its own level (level_source 'pickup')")
    pickup["level_init"] = float(level)
    setup_terms = {**config.command.setup_terms, "locomotion_command": dataclasses.replace(term, params={**term.params, "pickup": pickup})}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


START_PROBABILITY_PARAMS = {"pick": "pick_start_probability", "rise": "rise_start_probability", "place": "place_start_probability",
                            "carry": "carry_start_probability", "squat": "squat_start_probability",
                            "squat_rise": "squat_rise_probability", "walk": "walk_start_probability"}


def with_starts(config: Any, start: str) -> Any:
    if start == "setdown":
        raise ValueError("pickup.with_starts: SETDOWN starts need the worlds' own lift snapshots first; there is no film of them alone")
    if start not in START_PROBABILITY_PARAMS:
        raise ValueError(f"pickup.with_starts: start must be one of {sorted(START_PROBABILITY_PARAMS)}, got {start!r}")
    term = config.command.setup_terms["locomotion_command"]
    pickup = {**dict(term.params.get("pickup") or {}), **{name: 0.0 for name in START_PROBABILITY_PARAMS.values()},
              START_PROBABILITY_PARAMS[start]: 1.0, "starts_in_eval": True}
    setup_terms = {**config.command.setup_terms, "locomotion_command": dataclasses.replace(term, params={**term.params, "pickup": pickup})}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


def squat_curriculum_update(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    check = internal_state[SQUAT_CHECK_KEY] + 1
    due = check >= p.squat_curriculum_check_steps
    passed = internal_state["pickup_rate_picked_squat"] > p.squat_curriculum_threshold
    streak = jnp.where(due, jnp.where(passed, internal_state[SQUAT_STREAK_KEY] + 1, 0), internal_state[SQUAT_STREAK_KEY])
    step_down = streak >= p.squat_curriculum_streak
    d_min = jnp.where(step_down, jnp.maximum(internal_state[SQUAT_DMIN_KEY] - p.squat_curriculum_step, 0.0), internal_state[SQUAT_DMIN_KEY])
    return {SQUAT_DMIN_KEY: d_min, SQUAT_STREAK_KEY: jnp.where(step_down, 0, streak).astype(jnp.int32),
            SQUAT_CHECK_KEY: jnp.where(due, 0, check).astype(jnp.int32)}


def walk_boost_ramp_update(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    check = internal_state[WB_CHECK_KEY] + 1
    due = check >= p.wb_ramp_check_steps
    passed = internal_state["pickup_rate_picked_spawn"] > p.wb_ramp_threshold
    streak = jnp.where(due, jnp.where(passed, internal_state[WB_STREAK_KEY] + 1, 0), internal_state[WB_STREAK_KEY])
    step_up = streak >= p.wb_ramp_streak
    level = jnp.where(step_up, jnp.minimum(internal_state[WB_LEVEL_KEY] + p.wb_ramp_step, p.walk_out_boost), internal_state[WB_LEVEL_KEY])
    return {WB_LEVEL_KEY: level.astype(jnp.float32), WB_STREAK_KEY: jnp.where(step_up, 0, streak).astype(jnp.int32),
            WB_CHECK_KEY: jnp.where(due, 0, check).astype(jnp.int32)}


def walk_boost(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array | float:
    if p.walk_out_boost_ramp and WB_LEVEL_KEY in internal_state:
        return internal_state[WB_LEVEL_KEY]
    return p.walk_out_boost


def setdown_frontier(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the highest box height (m) at which a lift snapshot is taken."""
    if p.setdown_curriculum:
        return internal_state[SETDOWN_H_KEY]
    return jnp.asarray(p.setdown_h_max, dtype=jnp.float32)


def lift_snapshot_ready(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    start = internal_state[START_KEY]
    own = (start == SPAWN) | (start == PICK) | (start == SQUAT)
    free = ~internal_state[PLACED_KEY] & ~v.home & (internal_state["episode_length"] >= LSNAP_MIN_STEPS)
    if DOWN_KEY in internal_state:
        free = free & ~internal_state[DOWN_KEY]
    high = v.support_gap >= jnp.maximum(internal_state[LSNAP_AT_KEY], p.lift_height)
    if p.setdown_grip:
        # With setdown_grip the snapshot is taken while the box is still on the floor
        high = (v.support_gap <= p.setdown_grip_h) & (v.support_gap >= -0.01)
    over_rest = v.rest_shift <= p.setdown_snapshot_xy
    held = pads_on(p, v) & held_upright(p, v)
    from_floor = jnp.abs(v.bottom - v.support_gap - SETDOWN_FLOOR_Z) <= SETDOWN_FLOOR_TOL
    return (own & free & high & over_rest & held & from_floor & ~internal_state[LSNAP_TAKEN_KEY]
            & ~internal_state[LPEND_VALID_KEY])


def lift_snapshot_update(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any], now: Mapping[str, jax.Array],
                         pelvis_cos_tilt: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return the lift snapshot after this time step. now holds the state in the box rest frame."""
    ready = lift_snapshot_ready(p, v, internal_state)
    if p.setdown_snapshot_max_tilt > 0.0:
        if pelvis_cos_tilt is None:
            raise ValueError("pickup: setdown_snapshot_max_tilt needs the pelvis's cos tilt (env.py's _lift_snapshot passes it)")
        ready = ready & (pelvis_cos_tilt >= math.cos(p.setdown_snapshot_max_tilt))
    picked = internal_state[PICKED_KEY]

    def where(mask, new, old):
        return jnp.where(mask.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

    pending = {key: where(ready, value, internal_state[LPEND_KEYS[key]]) for key, value in now.items()}
    broke = ~pick_test(p, v)
    if p.setdown_grip:
        broke = jnp.zeros_like(broke)
    if DOWN_KEY in internal_state:
        broke = broke | internal_state[DOWN_KEY]
    held = (internal_state[LPEND_VALID_KEY] | ready) & ~(broke & ~picked)
    commit = held & picked
    out = {LPEND_KEYS[key]: value for key, value in pending.items()}
    out.update({key: where(commit, value, internal_state[key]) for key, value in pending.items()})
    out.update({LSNAP_HALF_KEY: where(commit, internal_state[HALF_KEY], internal_state[LSNAP_HALF_KEY]),
                LSNAP_MASS_KEY: where(commit, internal_state[MASS_KEY], internal_state[LSNAP_MASS_KEY]),
                LSNAP_VALID_KEY: internal_state[LSNAP_VALID_KEY] | commit, LSNAP_TAKEN_KEY: internal_state[LSNAP_TAKEN_KEY] | commit,
                LPEND_VALID_KEY: held & ~commit})
    return out


def setdown_curriculum_update(p: PickupParams, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    check = internal_state[SETDOWN_CHECK_KEY] + 1
    due = check >= p.setdown_curriculum_check_steps
    passed = internal_state["pickup_rate_placed_setdown"] > p.setdown_curriculum_threshold
    streak = jnp.where(due, jnp.where(passed, internal_state[SETDOWN_STREAK_KEY] + 1, 0), internal_state[SETDOWN_STREAK_KEY])
    step_up = streak >= p.setdown_curriculum_streak
    h = jnp.where(step_up, jnp.minimum(internal_state[SETDOWN_H_KEY] + p.setdown_h_step, p.setdown_h_max), internal_state[SETDOWN_H_KEY])
    return {SETDOWN_H_KEY: h, SETDOWN_STREAK_KEY: jnp.where(step_up, 0, streak).astype(jnp.int32),
            SETDOWN_CHECK_KEY: jnp.where(due, 0, check).astype(jnp.int32)}


def setdown_potential(p: PickupParams, v: PickupView) -> jax.Array:
    """Return the set-down potential (at most 0) of the box and pelvis heights over the target."""
    over = jnp.maximum(v.target_err[:, 1], 0.0)
    target_top = v.bottom - v.target_err[:, 1]
    pelvis = (v.box_pos[:, 2] - v.rel_yaw[:, 2]) - target_top
    return -over - p.setdown_k * jnp.maximum(pelvis - p.setdown_crouch, 0.0)


def pk_setdown_shaping(task: Any, internal_state: Mapping[str, Any], gamma: float = 0.99, dt: float = 0.02) -> jax.Array:
    p = _p()
    if not p.setdown_shaping:
        raise ValueError("pk_setdown_shaping needs pickup.setdown_shaping (the potential carried across steps)")
    v = _pv(task)
    phi = setdown_potential(p, v)
    paying = internal_state[SETDOWN_ZONE_KEY] & ~v.placed & ~internal_state[REACH_TERMINAL_KEY]
    return jnp.where(paying, (gamma * phi - internal_state[SETDOWN_POTENTIAL_KEY]) / dt, 0.0)


def phase_ladder(p: PickupParams, v: PickupView) -> jax.Array:
    """Return the number of completed task phases, 0 to 4."""
    at_box = (v.reach <= p.reach_radius) | v.picked | v.placed
    return (at_box.astype(jnp.float32) + v.picked.astype(jnp.float32) + (v.home & v.picked).astype(jnp.float32)
            + v.placed.astype(jnp.float32))


def pk_phase_ladder(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    return phase_ladder(_p(), _pv(task))


def _contact_level(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.02, carry: float = 1.0, after_pick: float = 1.0,
                   after_pick_s: float = 0.0) -> jax.Array:
    v = _pv(task)
    return (reach_value(_p(), v, sigma) * home_fade(_p(), internal_state, v.placed) * carry_factor(v, carry, after_pick, after_pick_s, internal_state)
            * pick_lump_factor(_p(), internal_state, v))


def pk_contact(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.02, carry: float = 1.0, after_pick: float = 1.0,
               after_pick_s: float = 0.0) -> jax.Array:
    return once_pay(_p(), internal_state, "pk_contact", _contact_level(task, internal_state, sigma, carry, after_pick, after_pick_s))


def _press_level(task: Any, internal_state: Mapping[str, Any], lo: float = 0.001, hi: float = 0.004, fall: float = 0.004,
                 carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0, live: float = 0.0) -> jax.Array:
    v = _pv(task)
    value = press_value(_p(), v, lo, hi, fall)
    if live > 0.0:
        value = jnp.where(v.picked & ~v.placed, press_squeeze(v, lo, hi, fall), value)
    return (value * home_fade(_p(), internal_state, v.placed) * carry_factor(v, carry, after_pick, after_pick_s, internal_state)
            * pick_lump_factor(_p(), internal_state, v))


def pk_press(task: Any, internal_state: Mapping[str, Any], lo: float = 0.001, hi: float = 0.004, fall: float = 0.004,
             carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0, live: float = 0.0) -> jax.Array:
    """Return the squeeze reward. With live > 0 it pays the live squeeze from pick-up to place."""
    value = _press_level(task, internal_state, lo, hi, fall, carry, after_pick, after_pick_s, live)
    return once_pay(_p(), internal_state, "pk_press", value)


def pk_steady(task: Any, internal_state: Mapping[str, Any], sigma_xy: float = 0.02, sigma_tilt: float = 0.004, lift_opens: float = 0.01) -> jax.Array:
    v = _pv(task)
    return steady_value(_p(), v, sigma_xy, sigma_tilt, lift_opens) * home_fade(_p(), internal_state, v.placed)


def home_held(p: PickupParams, v: PickupView) -> jax.Array:
    return v.home & v.picked & ~v.placed & (~released(p, v) | place_test(p, v))


def home_hold_factor(p: PickupParams, v: PickupView, factor: jax.Array | float, carry: float) -> jax.Array | float:
    if not p.home_hold_pay:
        return factor
    return jnp.where(home_held(p, v), carry, factor)


def _lift_level(task: Any, internal_state: Mapping[str, Any], carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0) -> jax.Array:
    v = _pv(task)
    p = _p()
    factor = home_hold_factor(p, v, carry_factor(v, carry, after_pick, after_pick_s, internal_state), carry)
    return lift_value(p, v) * home_fade(p, internal_state, v.placed) * factor * pick_lump_factor(p, internal_state, v)


def pk_lift(task: Any, internal_state: Mapping[str, Any], carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0) -> jax.Array:
    return once_pay(_p(), internal_state, "pk_lift", _lift_level(task, internal_state, carry, after_pick, after_pick_s))


def unload_requested(config: Any) -> bool:
    terms = getattr(getattr(config, "reward", None), "terms", None) or {}
    return UNLOAD_TERM in terms


def check_unload(p: PickupParams) -> None:
    if not p.box_physics:
        raise ValueError("pk_unload reads the box's contact forces: it needs pickup.box_physics")
    if UNLOAD_TERM not in once_names(p):
        raise ValueError("pk_unload is a once term: add 'unload' to pickup.once_terms (with once_pay_s > 0)")


def unload_share(mass: jax.Array, gravity: float, support_z: jax.Array, applied_z: jax.Array) -> jax.Array:
    """Return the share of the box weight that neither the support nor an applied force carries."""
    weight = mass * float(gravity)
    return jnp.clip((weight - support_z - applied_z) / jnp.maximum(weight, 1e-6), 0.0, 1.0).astype(jnp.float32)


def unload_alpha(dt: float, tau_s: float = UNLOAD_TAU_S) -> float:
    return 1.0 - math.exp(-float(dt) / float(tau_s))


def unload_update(spec: PickupSpec, internal_state: Mapping[str, Any], support_z: jax.Array, applied_z: jax.Array,
                  dt: float) -> Dict[str, jax.Array]:
    u = unload_share(internal_state[MASS_KEY], spec.gravity, support_z, applied_z)
    ema = internal_state[UNLOAD_EMA_KEY]
    return {UNLOAD_U_KEY: u, UNLOAD_EMA_KEY: (ema + unload_alpha(dt) * (u - ema)).astype(jnp.float32)}


def unload_gate(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any]) -> jax.Array:
    window = ~lifted_once(internal_state) & ~v.picked & ~v.placed & ~v.home
    if v.pick_open is not None:
        window = window & v.pick_open
    return window & box_held(p, v)


def _unload_level(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if UNLOAD_EMA_KEY not in internal_state:
        raise ValueError("pk_unload needs the unload state (the env keeps it when the term is in the config)")
    v = _pv(task)
    p = _p()
    value = jnp.where(unload_gate(p, v, internal_state), internal_state[UNLOAD_EMA_KEY], 0.0)
    return value * pick_lump_factor(p, internal_state, v)


def pk_unload(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Reward the robot's share of the box weight before the lift (moving average, paid once)."""
    return once_pay(_p(), internal_state, UNLOAD_TERM, _unload_level(task, internal_state))


def unload_log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    pre = (~lifted_once(internal_state) & ~internal_state[PLACED_KEY]).astype(jnp.float32)
    count = jnp.maximum(jnp.sum(pre), 1.0)
    return {"pickup_unload_u": jnp.sum(pre * internal_state[UNLOAD_U_KEY]) / count,
            "pickup_unload_ema": jnp.sum(pre * internal_state[UNLOAD_EMA_KEY]) / count}


def mass_bound_steps(p: PickupParams) -> int:
    return int(round(float(p.mass_bound_hold_s) / PROGRESS_DT))


def mass_bound_update(p: PickupParams, internal_state: Mapping[str, Any], done: jax.Array, timed_out: jax.Array,
                      dropped: jax.Array) -> Dict[str, jax.Array]:
    """Raise an environment's mass bound after a held pick and lower it after a timed-out miss."""
    b = internal_state[MASS_BOUND_KEY]
    start = internal_state[START_KEY]
    pick_step = internal_state[PICK_STEP_KEY]
    if DROPS_KEY in internal_state:
        dropped = dropped | (internal_state[DROPS_KEY] > 0)
    own = (pick_step >= 0) & (start != RISE) & (start != SQUAT_RISE)
    if p.mass_bound_up == "carry":
        up = done & own & ~dropped & (internal_state[MASS_BOUND_CARRY_KEY] >= mass_bound_steps(p))
    else:
        held = (internal_state["episode_length"] - pick_step) >= mass_bound_steps(p)
        up = done & internal_state[PICKED_KEY] & own & ~dropped & held
    down = done & timed_out & internal_state[MASS_BOUND_TOUCH_KEY] & ~up
    if p.box_set_small_share > 0.0:
        tall = ~box_set_small(p, internal_state[HALF_KEY])
        up, down = up & tall, down & tall
    step = float(p.mass_bound_step)
    lo, hi = p.mass_bound_range
    new = jnp.where(up, b * step, jnp.where(down, b / step, b))
    return {MASS_BOUND_KEY: jnp.clip(new, float(lo), float(hi)).astype(jnp.float32)}


def mass_bound_carry_count(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView, pelvis_height: jax.Array) -> jax.Array:
    count = internal_state[MASS_BOUND_CARRY_KEY]
    carrying = carried_away(v, float(p.mass_bound_rise), float(p.mass_bound_shift)) & (pelvis_height >= float(p.mass_bound_stand))
    return jnp.where(count >= mass_bound_steps(p), count, jnp.where(carrying, count + 1, 0)).astype(jnp.int32)


def mass_bound_log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    b = internal_state[MASS_BOUND_KEY]
    return {f"pickup_mass_bound_p{q}": jnp.quantile(b, q / 100.0) for q in (10, 50, 90)}


ONCE_VALUES = {"pk_reach": _reach_level, "pk_contact": _contact_level, "pk_press": _press_level, "pk_lift": _lift_level,
               UNLOAD_TERM: _unload_level}


def pk_hold(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.05, carry: float = 1.0, after_pick: float = 1.0,
            after_pick_s: float = 0.0) -> jax.Array:
    v = _pv(task)
    return hold_value(_p(), v, sigma) * home_fade(_p(), internal_state, v.placed) * carry_factor(v, carry, after_pick, after_pick_s, internal_state)


def grip_center_value(p: PickupParams, v: PickupView, sigma: float, at_home: bool = False) -> jax.Array:
    d2 = v.pad_local[..., 0] ** 2 + v.pad_local[..., 2] ** 2  # [num_envs, 2]
    value = jnp.mean(jnp.exp(-d2 / (sigma * sigma)), axis=-1)
    held = v.picked & ~v.placed & pads_on(p, v)
    if not (at_home or p.home_hold_pay):
        held = held & ~v.home
    return jnp.where(held, value, 0.0)


def pk_grip_center(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.05, at_home: bool = False) -> jax.Array:
    return grip_center_value(_p(), _pv(task), sigma, at_home)


def pk_place(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.1, sigma_near: float = 0.0, near_share: float = 0.5) -> jax.Array:
    v = _pv(task)
    return place_stand_gated(_p(), internal_state, graded_place_pay(internal_state, v.placed, place_value(_p(), v, sigma, sigma_near, near_share)))


def pk_place_xy(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.1) -> jax.Array:
    v = _pv(task)
    return graded_place_pay(internal_state, v.placed, place_xy_value(_p(), v, sigma))


def soft_touch(p: PickupParams, v: PickupView) -> jax.Array:
    if p.place_home_mat:
        return v.picked & ~v.placed & over_home_mat(p, v) & (v.mat_dz <= p.soft_landing_touch)
    return v.picked & ~v.placed & v.home & (v.target_err[:, 0] <= p.place_xy) & (v.target_err[:, 1] <= p.soft_landing_touch)


def soft_landing_value(p: PickupParams, v: PickupView, touched_before: jax.Array) -> jax.Array:
    speed2 = jnp.sum(v.box_vel * v.box_vel, axis=-1)
    first = soft_touch(p, v) & ~touched_before
    return jnp.where(first, jnp.exp(-speed2 / max(p.soft_landing_sigma ** 2, 1e-12)), 0.0)


def keep_clear_factor(p: PickupParams, v: PickupView, decoy_clearance: jax.Array) -> jax.Array:
    """Return the factor that falls to keep_clear_floor near a decoy or a shifted target box."""
    near = jnp.maximum(p.keep_clear_m - decoy_clearance, 0.0) / p.keep_clear_sigma
    g_decoy = jnp.exp(-near * near)
    shift = v.rest_shift / p.keep_clear_shift
    g_box = jnp.where(~v.picked & released(p, v), jnp.exp(-shift * shift), 1.0)
    return p.keep_clear_floor + (1.0 - p.keep_clear_floor) * g_decoy * g_box


def pk_soft_landing(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    p = _p()
    if p.soft_landing_sigma <= 0.0 or SOFT_TOUCH_KEY not in internal_state:
        raise ValueError("pk_soft_landing needs pickup.soft_landing_sigma > 0 (the touch latch)")
    return soft_landing_value(p, _pv(task), internal_state[SOFT_TOUCH_KEY])


def pk_release(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    v = _pv(task)
    return place_stand_gated(_p(), internal_state, graded_place_pay(internal_state, v.placed, release_value(_p(), v)))


def pk_done(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    v = _pv(task)
    return place_stand_gated(_p(), internal_state, graded_place_pay(internal_state, v.placed, done_value(_p(), v)))


def pk_sequence(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.02) -> jax.Array:
    return contact_sequence_value(_p(), _pv(task), sigma)


def pk_progress(task: Any, internal_state: Mapping[str, Any], turn_share: float = 0.25, carry: float = 1.0, after_pick: float = 1.0,
                after_pick_s: float = 0.0) -> jax.Array:
    """Reward the progress of the carried box on its way home, in [0, 1]."""
    v = _pv(task)
    turned = return_turned(_p(), internal_state, v)
    return progress_value(_p(), v, turned, internal_state[REST_KEY][:, :2], internal_state[TARGET_KEY][:, :2], turn_share,
                          internal_state.get(PROGRESS_WALK_KEY)) * carry_factor(v, carry, after_pick, after_pick_s, internal_state)


STAND_DOFS = (0, 3, 6, 9)  # hip pitch and knee of both legs


def stand_value(dof_pos: jax.Array, default_dof_pos: jax.Array, placed: jax.Array, sigma: float) -> jax.Array:
    idx = jnp.asarray(STAND_DOFS)
    err = dof_pos[:, idx] - default_dof_pos[:, idx]
    return jnp.where(placed, jnp.exp(-jnp.sum(err * err, axis=-1) / (sigma * sigma)), 0.0)


def pk_stand(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.5) -> jax.Array:
    return place_stand_gated(_p(), internal_state, stand_value(task.dof_pos, task.default_dof_pos, _pv(task).placed, sigma))


ARM_DOFS_G1 = tuple(range(15, 29))  # used when no DOF names are set


def arm_dofs() -> Tuple[int, ...]:
    names = _ACTIVE.get("dof_names")
    if not names:
        return ARM_DOFS_G1
    return tuple(i for i, n in enumerate(names) if any(k in n for k in ("shoulder", "elbow", "wrist")))


def _walk_arm_angles() -> Dict[str, float]:
    from holosoma.config_values.robot import g1_29dof

    return {n: float(a) for n, a in g1_29dof.init_state.default_joint_angles.items() if any(k in n for k in ("shoulder", "elbow", "wrist"))}


WALK_ARM_ANGLES = _walk_arm_angles()
PREGRASP_ARM_ANGLES = arm_angles(PREGRASP_MEDIUM)
G1_ARM_NAMES = ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
                "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
                "right_wrist_pitch_joint", "right_wrist_yaw_joint")
ARM_TARGETS = ("walk", "default")


def _arm_pose(angles: Dict[str, float], idx: Tuple[int, ...], dof_names: Tuple[str, ...] | None = None) -> np.ndarray:
    names = dof_names if dof_names is not None else _ACTIVE.get("dof_names")
    if names:
        joint_names = [str(names[i]) for i in idx]
    elif tuple(idx) == ARM_DOFS_G1:
        joint_names = list(G1_ARM_NAMES)
    else:
        raise ValueError("arm pose: no DOF names for these indices")
    missing = [n for n in joint_names if n not in angles]
    if missing:
        raise ValueError(f"arm pose: no angle for {missing}")
    return np.asarray([angles[n] for n in joint_names], dtype=np.float32)


def pregrasp_arm_pose(idx: Tuple[int, ...], dof_names: Tuple[str, ...] | None = None) -> np.ndarray:
    return _arm_pose(PREGRASP_ARM_ANGLES, idx, dof_names)


def walk_arm_pose(idx: Tuple[int, ...], dof_names: Tuple[str, ...] | None = None) -> np.ndarray:
    return _arm_pose(WALK_ARM_ANGLES, idx, dof_names)




def walk_out(p: PickupParams, v: PickupView) -> jax.Array:
    """Return True on the walk out, before the pick-up and far from the box."""
    return ~v.picked & walk_out_far(p, v)


def walk_out_far(p: PickupParams, v: PickupView) -> jax.Array:
    if p.walk_to_ring:
        return outside_stand_ring(p, v)
    return v.reach > p.reach_radius


def arm_targets(p: PickupParams, v: PickupView, default_dof_pos: jax.Array, idx: Tuple[int, ...], target: str = "walk") -> jax.Array:
    if target not in ARM_TARGETS:
        raise ValueError(f"arm target must be one of {ARM_TARGETS}, not {target!r}")
    i = jnp.asarray(idx)
    default = default_dof_pos[:, i]
    if target == "default":
        return default
    walk = jnp.asarray(walk_arm_pose(idx), dtype=default.dtype)[None]
    pre = jnp.asarray(pregrasp_arm_pose(idx), dtype=default.dtype)[None]
    out = (~v.picked & (v.reach > p.reach_radius)) if (p.walk_to_ring and p.walk_to_ring_arms_at_reach) else walk_out(p, v)
    return jnp.broadcast_to(jnp.where(out[:, None], walk, pre), default.shape)


def arms_free(p: PickupParams, v: PickupView) -> jax.Array:
    return (~v.picked & (v.reach > p.reach_radius)) | v.placed


def arms_nominal_value(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, sigma: float,
                       idx: Tuple[int, ...], target: str = "walk", outside: float = 1.0) -> jax.Array:
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, target)
    value = jnp.exp(-jnp.sum(err * err, axis=-1) / (sigma * sigma))
    return jnp.where(arms_free(p, v), value, outside)


def pk_arms_nominal(task: Any, internal_state: Mapping[str, Any], sigma: float = 1.0, target: str = "walk", outside: float = 1.0) -> jax.Array:
    return arms_nominal_value(_p(), _pv(task), task.dof_pos, task.default_dof_pos, sigma, arm_dofs(), target, outside)


def arms_l2_value(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, cap: float,
                  idx: Tuple[int, ...], target: str = "walk", outside: float = 1.0) -> jax.Array:
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, target)
    dev = jnp.sum(err * err, axis=-1)
    value = 1.0 - jnp.minimum(dev, cap) / cap
    return jnp.where(arms_free(p, v), value, outside)


def pk_arms_l2(task: Any, internal_state: Mapping[str, Any], cap: float = 40.0, target: str = "walk", outside: float = 1.0) -> jax.Array:
    return arms_l2_value(_p(), _pv(task), task.dof_pos, task.default_dof_pos, cap, arm_dofs(), target, outside)


def arms_pen_value(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, cap: float,
                   idx: Tuple[int, ...], after_place: bool = True, target: str = "walk") -> jax.Array:
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, target)
    dev = jnp.minimum(jnp.sum(err * err, axis=-1), cap)
    zone = arms_free(p, v) if after_place else (~v.picked & (v.reach > p.reach_radius))
    return jnp.where(zone, dev, 0.0)


def pk_arms_pen(task: Any, internal_state: Mapping[str, Any], cap: float = 20.0, after_place: bool = True, target: str = "walk") -> jax.Array:
    return arms_pen_value(_p(), _pv(task), task.dof_pos, task.default_dof_pos, cap, arm_dofs(), after_place, target)


ARM_WALK_WEIGHTS = (50.0,) * 14  # per arm joint
def arm_match_factor(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, idx: Tuple[int, ...],
                     action_rate: jax.Array | None = None, boost: jax.Array | float | None = None) -> jax.Array:
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, "walk")
    factor = jnp.exp(-jnp.sum(err * err, axis=-1) / max(p.arm_match_sigma2, 1e-6)) * (p.walk_out_boost if boost is None else boost)
    if p.walk_out_ar_tau > 0.0:
        if action_rate is None:
            raise ValueError("pickup.walk_out_ar_tau: arm_match_factor needs the step's action rate")
        factor = factor * jnp.exp(-action_rate / p.walk_out_ar_tau)
    return jnp.where(arms_walk(p, v, 0.10, False), factor, 1.0)


def arms_walk(p: PickupParams, v: PickupView, hands_off: float, after_place: bool = False) -> jax.Array:
    walk_out = ~v.picked & (v.reach > p.reach_radius)
    if not after_place:
        return walk_out
    return walk_out | (v.placed & jnp.all(v.pad_clear >= hands_off, axis=-1))


def arms_walk_value(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, weights: Tuple[float, ...],
                    idx: Tuple[int, ...], hands_off: float, after_place: bool = False, target: str = "walk") -> jax.Array:
    if len(weights) != len(idx):
        raise ValueError(f"pk_arms_walk: {len(weights)} arm weights for {len(idx)} arm joints")
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, target)
    value = jnp.sum(jnp.asarray(weights, dtype=jnp.float32)[None] * err * err, axis=-1)
    return jnp.where(arms_walk(p, v, hands_off, after_place), value, 0.0)


def pk_arms_walk(task: Any, internal_state: Mapping[str, Any], arm_weights: Tuple[float, ...] = ARM_WALK_WEIGHTS,
                 hands_off: float = 0.10, after_place: bool = False, target: str = "walk") -> jax.Array:
    return arms_walk_value(_p(), _pv(task), task.dof_pos, task.default_dof_pos, tuple(arm_weights), arm_dofs(), hands_off, after_place,
                           target)


def pk_arms_walk_fixed(task: Any, internal_state: Mapping[str, Any], arm_weights: Tuple[float, ...] = ARM_WALK_WEIGHTS,
                       hands_off: float = 0.10, after_place: bool = False, target: str = "walk") -> jax.Array:
    """Return pk_arms_walk under a second name, for a weight outside the penalty curriculum."""
    return pk_arms_walk(task, internal_state, arm_weights, hands_off, after_place, target)


def arms_pose_value(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array, weights: Tuple[float, ...],
                    idx: Tuple[int, ...], target: str = "walk") -> jax.Array:
    if len(weights) != len(idx):
        raise ValueError(f"pk_arms_pose: {len(weights)} arm weights for {len(idx)} arm joints")
    i = jnp.asarray(idx)
    err = dof_pos[:, i] - arm_targets(p, v, default_dof_pos, idx, target)
    return jnp.sum(jnp.asarray(weights, dtype=jnp.float32)[None] * err * err, axis=-1)


def pk_arms_pose(task: Any, internal_state: Mapping[str, Any], arm_weights: Tuple[float, ...] = (5.0,) * 14, target: str = "walk") -> jax.Array:
    return arms_pose_value(_p(), _pv(task), task.dof_pos, task.default_dof_pos, tuple(arm_weights), arm_dofs(), target)


def carry_l2_value(p: PickupParams, v: PickupView, cap: float, outside: float = 1.0) -> jax.Array:
    value = 1.0 - jnp.minimum(v.carry_err * v.carry_err, cap) / cap
    return jnp.where(v.picked & ~v.home & ~v.placed, value, outside)


def pk_carry_l2(task: Any, internal_state: Mapping[str, Any], cap: float = 0.5, outside: float = 1.0, carry: float = 1.0,
                after_pick: float = 1.0, after_pick_s: float = 0.0) -> jax.Array:
    v = _pv(task)
    return carry_l2_value(_p(), v, cap, outside) * carry_factor(v, carry, after_pick, after_pick_s, internal_state)


def carried_away(v: PickupView, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    risen = v.support_gap >= rise_clearance
    if carry_shift > 0.0:
        risen = risen | (v.rest_shift >= carry_shift)
    return v.picked & ~v.home & ~v.placed & risen


def carry_factor(v: PickupView, carry: float = 1.0, after_pick: float = 1.0, after_pick_s: float = 0.0,
                 internal_state: Mapping[str, Any] | None = None) -> jax.Array | float:
    if carry == 1.0 and after_pick == 1.0:
        return 1.0
    factor = 1.0
    if after_pick != 1.0:
        late = v.picked
        if after_pick_s > 0.0:
            if internal_state is None:
                raise ValueError("pickup: after_pick_s needs the episode step and the pick-up step")
            pick_step = internal_state[PICK_STEP_KEY]
            since = (internal_state["episode_length"] - pick_step).astype(jnp.float32) * PROGRESS_DT
            late = late & ((pick_step < 0) | (since >= after_pick_s))
        factor = jnp.where(late, after_pick, 1.0)
    return jnp.where(carried_away(v, CARRY_RISE, CARRY_SHIFT), carry, factor)


def carry_hold_factor(p: PickupParams, v: PickupView) -> jax.Array:
    if p.carry_hold_sigma <= 0.0:
        raise ValueError("pickup: carry_hold_factor needs carry_hold_sigma > 0")
    return jnp.where(carried_away(v, CARRY_RISE, CARRY_SHIFT), hold_value(p, v, p.carry_hold_sigma), 1.0)


def stage_factor(p: PickupParams, v: PickupView, near_goal: jax.Array | None = None) -> jax.Array:
    if p.sf_form not in ("binary", "hold"):
        raise ValueError(f"pickup: stage_factor needs sf_form 'binary' or 'hold', not {p.sf_form!r}")
    told_home = v.phase >= 2
    with_box = v.picked | v.placed
    f = jnp.where(told_home & ~with_box, p.sf_low, 1.0)
    if p.sf_form == "hold":
        carrying = carried_away(v, CARRY_RISE, CARRY_SHIFT)
        f = jnp.where(carrying, p.sf_low + (1.0 - p.sf_low) * hold_value(p, v, p.sf_hold_sigma), f)
    if p.sf_task:
        if near_goal is None:
            raise ValueError("pickup: the task factor (sf_task) needs near_goal, the command's slowdown radius test")
        pick_stage, home_stage = sf_task_stages(v, near_goal)
        f = jnp.where(pick_stage, p.sf_pick_floor + (1.0 - p.sf_pick_floor) * sf_pick_progress(p, v), f)
        f = jnp.where(home_stage, p.sf_place_floor + (1.0 - p.sf_place_floor) * sf_place_progress(p, v), f)
    return f.astype(jnp.float32)


# Params and weights of the pick and place terms that the task factor reads
SF_PICK_REACH = (0.5, 0.1, 0.5)
SF_PICK_CONTACT_SIGMA = 0.02
SF_PICK_PRESS = (0.001, 0.004, 0.004)
SF_PICK_STEADY = (0.02, 0.004, 0.01)
SF_PICK_WEIGHTS = (4.0, 6.0, 4.0, 8.0)  # reach, contact, press, lift
SF_PLACE_KERNEL = (0.4, 0.1, 0.5)
SF_PLACE_WEIGHTS = (8.0, 4.0, 6.0)  # place, release, done


def sf_task_stages(v: PickupView, near_goal: jax.Array) -> Tuple[jax.Array, jax.Array]:
    pick_stage = ~v.picked & ~v.placed & (v.phase <= 1) & near_goal
    home_stage = v.picked & ~v.placed & (v.home | ((v.phase == 2) & near_goal))
    return pick_stage, home_stage


def sf_pick_progress(p: PickupParams, v: PickupView) -> jax.Array:
    steady = steady_value(p, v, *SF_PICK_STEADY)
    w_reach, w_contact, w_press, w_lift = SF_PICK_WEIGHTS
    total = (w_reach * reach_value(p, v, *SF_PICK_REACH) * steady + w_contact * reach_value(p, v, SF_PICK_CONTACT_SIGMA) * steady
             + w_press * press_value(p, v, *SF_PICK_PRESS) * steady + w_lift * lift_value(p, v))
    return jnp.clip(total / sum(SF_PICK_WEIGHTS), 0.0, 1.0)


def sf_place_progress(p: PickupParams, v: PickupView) -> jax.Array:
    w_place, w_release, w_done = SF_PLACE_WEIGHTS
    total = (w_place * place_value(p, v, *SF_PLACE_KERNEL) + w_release * release_value(p, v) + w_done * done_value(p, v))
    return jnp.clip(total / sum(SF_PLACE_WEIGHTS), 0.0, 1.0)


def arrival_factor_band(p: PickupParams, d: jax.Array, walk_out: jax.Array, picked: jax.Array) -> jax.Array:
    return walk_out & ~picked & (d >= p.arrival_factor_band_near) & (d <= p.arrival_factor_band_far)


def pick_stand_on(p: PickupParams) -> bool:
    return p.pick_stand_s > 0.0


def pick_stand_initial(num_envs: int) -> Dict[str, jax.Array]:
    return {PICK_STAND_COUNT_KEY: jnp.full((num_envs,), PICK_STAND_COUNT_START, dtype=jnp.float32),
            PICK_STAND_GATE_KEY: jnp.ones((num_envs,), dtype=jnp.float32)}


def pick_stand_update(p: PickupParams, count: jax.Array, contact: jax.Array, general_scale: jax.Array, dt: float) -> Dict[str, jax.Array]:
    both = jnp.all(contact, axis=-1)
    new = jnp.where(both, jnp.minimum(count + 1.0, PICK_STAND_COUNT_START), 0.0).astype(jnp.float32)
    planted = jnp.minimum(new * float(dt) / p.pick_stand_s, 1.0)
    gate = (1.0 - general_scale * (1.0 - planted)).astype(jnp.float32)
    return {PICK_STAND_COUNT_KEY: new, PICK_STAND_GATE_KEY: gate}


def pick_window_on(p: PickupParams) -> bool:
    return p.pick_window is not None


def pick_window_draw(p: PickupParams, key: jax.Array, starts: jax.Array, root_xy: jax.Array, rest_xy: jax.Array, half_x: jax.Array,
                     dt: float) -> jax.Array:
    """Draw the pick window of a new episode in time steps, 0 for non-home starts."""
    lo, hi = p.pick_window
    ratio = jax.random.uniform(key, starts.shape, minval=lo, maxval=hi)
    d0 = jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(root_xy - rest_xy), axis=-1)) - (p.pick_standoff + half_x), 0.0)
    seconds = jnp.clip(ratio * d0 / p.pick_window_speed, 0.0, p.pick_window_max_s)
    return jnp.where(starts == SPAWN, jnp.round(seconds / float(dt)), 0.0).astype(jnp.int32)


def pick_window_open(p: PickupParams, internal_state: Mapping[str, Any]) -> jax.Array | bool:
    if not pick_window_on(p):
        return True
    return internal_state[HELPER_T_KEY] >= internal_state[PICK_WINDOW_KEY]


def _pick_window_encode(p: PickupParams, steps: jax.Array) -> jax.Array:
    top = jnp.log1p(p.pick_window_max_s / PROGRESS_DT / PICK_WINDOW_LOG_UNIT)
    return (2.0 * jnp.log1p(steps.astype(jnp.float32) / PICK_WINDOW_LOG_UNIT) / top - 1.0).astype(jnp.float32)


def pk_pick_time(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the told pick time in a log encoding within [-1, 1]."""
    p = _p()
    if not pick_window_on(p):
        raise ValueError("pk_pick_time needs pickup.pick_window")
    return _pick_window_encode(p, internal_state[PICK_WINDOW_KEY])[:, None]


def pk_pick_left(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    p = _p()
    if not pick_window_on(p):
        raise ValueError("pk_pick_left needs pickup.pick_window")
    left = jnp.maximum(internal_state[PICK_WINDOW_KEY] - internal_state[HELPER_T_KEY], 0)
    return _pick_window_encode(p, left)[:, None]


def pick_lump_factor(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView) -> jax.Array | float:
    if not (pick_stand_on(p) or pick_window_on(p)):
        return 1.0
    gate = internal_state[PICK_STAND_GATE_KEY] if pick_stand_on(p) else jnp.ones(v.picked.shape, dtype=jnp.float32)
    if pick_window_on(p):
        gate = jnp.where(pick_window_open(p, internal_state), gate, 0.0)
    return jnp.where(v.picked, 1.0, gate)


def pick_stand_factor(p: PickupParams, internal_state: Mapping[str, Any], v: PickupView) -> jax.Array | float:
    if not pick_stand_on(p):
        return 1.0
    return jnp.where(v.picked, 1.0, internal_state[PICK_STAND_GATE_KEY])


def pick_stand_log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"pick_stand_gate": jnp.mean(internal_state[PICK_STAND_GATE_KEY]),
            "pick_stand_planted": jnp.mean((internal_state[PICK_STAND_COUNT_KEY] > 0.0).astype(jnp.float32))}


def arrival_factor_band_sums(p: PickupParams, band: jax.Array, speed: jax.Array, told: jax.Array) -> Tuple[jax.Array, jax.Array]:
    if p.arrival_factor_excess == "over":
        return band * jnp.maximum(speed - told, 0.0), jnp.zeros_like(told)
    return band * speed, band * told


def arrival_excess(sum_v: jax.Array, sum_t: jax.Array, count: jax.Array) -> jax.Array:
    """Return the band's mean speed minus its mean told speed, 0 before the first band step."""
    n = jnp.maximum(count, 1.0)
    return jnp.where(count > 0.0, sum_v / n - sum_t / n, 0.0)


def walk_arm_d2(p: PickupParams, v: PickupView, dof_pos: jax.Array, default_dof_pos: jax.Array) -> jax.Array:
    idx = arm_dofs()
    err = dof_pos[:, jnp.asarray(idx)] - arm_targets(p, v, default_dof_pos, idx, "walk")
    return jnp.sum(err * err, axis=-1)


AAG_PLACE_RATE_KEY = f"pickup_rate_placed_{START_TYPES[SPAWN]}"


PICK_PRICE_RATE_KEY = f"pickup_rate_picked_{START_TYPES[SPAWN]}"


def pick_price_scale(p: PickupParams, v: PickupView, internal_state: Mapping[str, Any], penalty_scale: jax.Array) -> jax.Array:
    pick, _, _ = sb_phases(p, v, internal_state)
    rate = jnp.clip(internal_state[PICK_PRICE_RATE_KEY], 0.0, 1.0)
    return jnp.where(pick & ~v.picked, penalty_scale * rate, penalty_scale)


def aag_on_scale(p: PickupParams, internal_state: dict, penalty_scale: jax.Array) -> jax.Array:
    if p.aag_scale == "place":
        return jnp.clip(internal_state[AAG_PLACE_RATE_KEY], 0.0, 1.0)
    return penalty_scale


def approach_arm_factor(p: PickupParams, d2_mean: jax.Array, general_scale: jax.Array) -> jax.Array:
    over = jnp.maximum(d2_mean - p.aag_ok, 0.0)
    return (1.0 - general_scale * (1.0 - jnp.exp(-over / max(p.aag_sigma, 1e-6)))).astype(jnp.float32)


# Step count in the band: last contacts [num_envs, 2], touch-downs and seconds [num_envs]
SR_CONTACT_KEY, SR_TD_KEY, SR_T_KEY = "pickup_sr_contact", "pickup_sr_td", "pickup_sr_t"
SR_CONTACT_ON_M, SR_CONTACT_OFF_M = 0.02, 0.03  # m, hysteresis of the foot contact


def band_step_update(feet_over: jax.Array, contact_prev: jax.Array, band: jax.Array, td_sum: jax.Array, t_sum: jax.Array,
                     dt: float) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    contact = jnp.where(feet_over <= SR_CONTACT_ON_M, True, jnp.where(feet_over > SR_CONTACT_OFF_M, False, contact_prev))
    touch = jnp.sum((contact & ~contact_prev).astype(jnp.float32), axis=-1)
    inside = band.astype(jnp.float32)
    return contact, touch, (td_sum + inside * touch).astype(jnp.float32), (t_sum + inside * dt).astype(jnp.float32)


def band_step_rate(td_sum: jax.Array, t_sum: jax.Array, min_s: float) -> jax.Array:
    return (td_sum / jnp.maximum(t_sum, min_s)).astype(jnp.float32)


def step_rate_gate(p: PickupParams, rate: jax.Array, general_scale: jax.Array) -> jax.Array:
    if p.srg_rate <= 0.0:
        return jnp.ones_like(rate, dtype=jnp.float32)
    over = jnp.maximum(rate - p.srg_rate, 0.0)
    gate = 1.0 - general_scale * (1.0 - jnp.exp(-(over * over) / (p.srg_sigma * p.srg_sigma)))
    return (p.srg_floor + (1.0 - p.srg_floor) * gate).astype(jnp.float32)


# Step length and swing time in the band: air time, lift-off xy and seen flag per foot, band sums
RG_AIR_KEY, RG_LIFT_KEY, RG_SEEN_KEY = "pickup_rg_air", "pickup_rg_lift", "pickup_rg_seen"
RG_LEN_SUM_KEY, RG_SWING_SUM_KEY = "pickup_rg_len_sum", "pickup_rg_swing_sum"


def rush_gates_on(p: PickupParams) -> bool:
    return p.slg_len > 0.0 or p.swg_s > 0.0


def band_steps_on(p: PickupParams) -> bool:
    return p.srg_rate > 0.0 or p.approach_log or rush_gates_on(p) or p.rrg_ratio > 0.0 or p.srgr_rate > 0.0 or p.cmg_sigma > 0.0


# Clock match gate: sums of the feet phase value and step counts in the near and far band
CM_NEAR_SUM_KEY, CM_NEAR_N_KEY, CM_FAR_SUM_KEY, CM_FAR_N_KEY = "pickup_cm_near_sum", "pickup_cm_near_n", "pickup_cm_far_sum", "pickup_cm_far_n"


def clock_match_gate(p: PickupParams, near_sum: jax.Array, near_n: jax.Array, far_sum: jax.Array, far_n: jax.Array,
                     general_scale: jax.Array, dt: float) -> jax.Array:
    if p.cmg_sigma <= 0.0:
        return jnp.ones_like(near_sum, dtype=jnp.float32)
    m_near = near_sum / jnp.maximum(near_n, 1.0)
    m_far = far_sum / jnp.maximum(far_n, 1.0)
    deficit = jnp.maximum(m_far - m_near, 0.0)
    gate = 1.0 - general_scale * (1.0 - jnp.exp(-(deficit * deficit) / (p.cmg_sigma * p.cmg_sigma)))
    ready = (near_n * dt >= p.srg_min_s) & (far_n * dt >= p.rrg_min_far_s)
    return (p.cmg_floor + (1.0 - p.cmg_floor) * jnp.where(ready, gate, 1.0)).astype(jnp.float32)


# Real steps in the band: steps since lift-off, apex and swing flag per foot, real touch-downs
RS_N_KEY, RS_APEX_KEY, RS_LIFTED_KEY, RS_TD_KEY = "pickup_rs_n", "pickup_rs_apex", "pickup_rs_lifted", "pickup_rs_td"


def real_swing_steps(dt: float, swing_s: float) -> int:
    """Return the fewest time steps k with k * dt >= swing_s, with dt rounded to float32 first."""
    dt32 = float(np.float32(dt))
    k = 1
    while k * dt32 < swing_s:
        k += 1
    return k


def real_step_update(feet_over: jax.Array, contact_prev: jax.Array, contact: jax.Array, n_air: jax.Array, apex: jax.Array,
                     lifted: jax.Array, min_steps: int, min_apex: float) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    lift = contact_prev & ~contact
    air = ~contact_prev & ~contact & lifted
    td = ~contact_prev & contact & lifted
    real = td & (n_air + 1.0 >= float(min_steps)) & (apex >= min_apex)
    n_new = jnp.where(lift, 0.0, jnp.where(air, n_air + 1.0, n_air))
    apex_new = jnp.where(lift, 0.0, jnp.where(air, jnp.maximum(apex, feet_over), apex))
    lifted_new = jnp.where(lift, True, jnp.where(td, False, lifted))
    return real, n_new.astype(jnp.float32), apex_new.astype(jnp.float32), lifted_new


def real_rate_gate(p: PickupParams, rate: jax.Array, general_scale: jax.Array) -> jax.Array:
    if p.srgr_rate <= 0.0:
        return jnp.ones_like(rate, dtype=jnp.float32)
    over = jnp.maximum(rate - p.srgr_rate, 0.0)
    return (1.0 - general_scale * (1.0 - jnp.exp(-(over * over) / (p.srgr_sigma * p.srgr_sigma)))).astype(jnp.float32)


# Far band: touch-downs and seconds
RR_TD_FAR_KEY, RR_T_FAR_KEY = "pickup_rr_td_far", "pickup_rr_t_far"


def relative_rate_gate(p: PickupParams, rate_near: jax.Array, td_far: jax.Array, t_far: jax.Array,
                       general_scale: jax.Array) -> jax.Array:
    if p.rrg_ratio <= 0.0:
        return jnp.ones_like(rate_near, dtype=jnp.float32)
    rate_far = td_far / jnp.maximum(t_far, p.srg_min_s)
    over = jnp.maximum(rate_near / jnp.maximum(rate_far, 1.0) - p.rrg_ratio, 0.0)
    gate = 1.0 - general_scale * (1.0 - jnp.exp(-(over * over) / (p.rrg_sigma * p.rrg_sigma)))
    gate = jnp.where(t_far >= p.rrg_min_far_s, gate, 1.0)
    return (p.rrg_floor + (1.0 - p.rrg_floor) * gate).astype(jnp.float32)


def band_rush_update(feet_xy: jax.Array, contact_prev: jax.Array, contact: jax.Array, air_prev: jax.Array, lift_prev: jax.Array,
                     seen_prev: jax.Array, band: jax.Array, len_sum: jax.Array, swing_sum: jax.Array, dt: float
                     ) -> tuple[jax.Array, ...]:
    lift = contact_prev & ~contact
    touch = contact & ~contact_prev
    step_len = 0.5 * jnp.sqrt(jnp.sum(jnp.square(feet_xy - lift_prev), axis=-1))
    swing = air_prev
    air = jnp.where(contact, 0.0, air_prev + dt)
    lift_xy = jnp.where((contact | (lift & ~seen_prev))[..., None], feet_xy, lift_prev)
    seen = seen_prev | contact | lift
    inside = touch & band[:, None]
    len_sum = len_sum + jnp.sum(jnp.where(inside, step_len, 0.0), axis=-1)
    swing_sum = swing_sum + jnp.sum(jnp.where(inside, swing, 0.0), axis=-1)
    return (air.astype(jnp.float32), lift_xy.astype(jnp.float32), seen, touch, step_len.astype(jnp.float32), swing.astype(jnp.float32),
            len_sum.astype(jnp.float32), swing_sum.astype(jnp.float32))


def band_mean(total: jax.Array, count: jax.Array) -> jax.Array:
    return jnp.where(count > 0.0, total / jnp.maximum(count, 1.0), 0.0).astype(jnp.float32)


def _short_gate(target: float, sigma: float, value: jax.Array, count: jax.Array, general_scale: jax.Array) -> jax.Array:
    """Return the gate that closes as value falls under target, 1 before the first touch-down."""
    if target <= 0.0:
        return jnp.ones_like(value, dtype=jnp.float32)
    under = jnp.maximum(target - value, 0.0)
    gate = 1.0 - general_scale * (1.0 - jnp.exp(-(under * under) / (sigma * sigma)))
    return jnp.where(count > 0.0, gate, 1.0).astype(jnp.float32)


def step_length_gate(p: PickupParams, len_band: jax.Array, count: jax.Array, general_scale: jax.Array) -> jax.Array:
    return _short_gate(p.slg_len, p.slg_sigma, len_band, count, general_scale)


def swing_time_gate(p: PickupParams, swing_band: jax.Array, count: jax.Array, general_scale: jax.Array) -> jax.Array:
    return _short_gate(p.swg_s, p.swg_sigma, swing_band, count, general_scale)


def rush_scale(p: PickupParams, general_scale: jax.Array) -> jax.Array:
    return jnp.ones_like(general_scale) if p.rush_gates_full else general_scale


def arrival_factor(p: PickupParams, excess: jax.Array, general_scale: jax.Array) -> jax.Array:
    over = jnp.maximum(excess - p.arrival_factor_margin, 0.0)
    return (1.0 - general_scale * (1.0 - jnp.exp(-(over * over) / p.arrival_factor_sigma2))).astype(jnp.float32)


def arrival_factor_until_lift(p: PickupParams, factor: jax.Array, picked: jax.Array) -> jax.Array:
    if not p.arrival_factor_ends_at_lift:
        return factor
    return jnp.where(picked, 1.0, factor).astype(jnp.float32)


def upright_factor(p: PickupParams, v: PickupView, torso_quat_xyzw: jax.Array, dof_pos: jax.Array, default_dof_pos: jax.Array,
                   walking: jax.Array, base_quat_xyzw: jax.Array | None = None, band: jax.Array | None = None,
                   posture_free: jax.Array | None = None) -> jax.Array:
    if p.upright_factor_tilt_sigma2 <= 0.0 or p.upright_factor_arm_scale <= 0.0:
        raise ValueError("pickup: upright_factor needs upright_factor_tilt_sigma2 > 0 and upright_factor_arm_scale > 0")
    if not 0.0 <= float(p.upright_factor_floor) < 1.0:
        raise ValueError(f"pickup: upright_factor_floor must be in [0, 1), got {p.upright_factor_floor!r}")
    fl = float(p.upright_factor_floor)

    def _floored(part):
        return part if fl <= 0.0 else fl + (1.0 - fl) * part

    x, y = torso_quat_xyzw[:, 0], torso_quat_xyzw[:, 1]
    tilt = jnp.arccos(jnp.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    tilt = jnp.maximum(tilt - p.upright_factor_tilt_band, 0.0)
    factor = _floored(jnp.exp(-(tilt * tilt) / p.upright_factor_tilt_sigma2))
    idx = arm_dofs()
    err = dof_pos[:, jnp.asarray(idx)] - arm_targets(p, v, default_dof_pos, idx, "walk")
    d2 = jnp.sum(err * err, axis=-1)
    walk_out = ~v.picked & (v.reach > p.reach_radius)
    if p.arm_walk_to_ring:
        walk_out = ~v.picked & outside_stand_ring(p, v)
    if band is not None:
        walk_out = walk_out & ~band
    if not p.upright_factor_no_arm:
        factor = factor * jnp.where(walk_out, _floored(jnp.exp(-d2 / p.upright_factor_arm_scale)), 1.0)
    if p.upright_factor_pelvis_sigma2 > 0.0:
        if base_quat_xyzw is None:
            raise ValueError("pickup: upright_factor_pelvis_sigma2 needs the base quaternion")
        bx, by = base_quat_xyzw[:, 0], base_quat_xyzw[:, 1]
        pelvis = jnp.arccos(jnp.clip(1.0 - 2.0 * (bx * bx + by * by), -1.0, 1.0))
        factor = factor * _floored(jnp.exp(-(pelvis * pelvis) / p.upright_factor_pelvis_sigma2))
    if posture_free is not None:
        walking = walking & ~posture_free
    return jnp.where(walking, factor, 1.0).astype(jnp.float32)


def sf_pick_window(p: PickupParams, v: PickupView, counting: jax.Array) -> jax.Array:
    in_zone = sb_zone_dist(p, v) <= p.sb_pick_radius
    window = (v.phase <= 1) & counting & ~v.home & ~v.placed & (in_zone | v.picked)
    return window.astype(jnp.float32)


def carry_pen_value(p: PickupParams, v: PickupView, cap: float, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    carrying = carried_away(v, rise_clearance, carry_shift)
    return jnp.where(carrying, jnp.minimum(v.carry_err * v.carry_err, cap), 0.0)


def pk_carry_pen(task: Any, internal_state: Mapping[str, Any], cap: float = 0.1, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    return carry_pen_value(_p(), _pv(task), cap, rise_clearance, carry_shift)


def pk_approach(task: Any, internal_state: Mapping[str, Any], length: float = 5.0, arrive: float = 0.5) -> jax.Array:
    return approach_value(_p(), _pv(task), length, arrive)


def _command_tracking(task: Any, internal_state: Mapping[str, Any], tracking_sigma: float, turn_yaw_sigma: float) -> jax.Array:
    from forget_me_not.environments.jax import rewards as rewards_module

    return rewards_module.tracking_lin_vel(task, internal_state, tracking_sigma=tracking_sigma, turn_yaw_sigma=turn_yaw_sigma)


def pk_gate_track(task: Any, internal_state: Mapping[str, Any], tracking_sigma: float = 0.25, turn_yaw_sigma: float = 0.25) -> jax.Array:
    v = _pv(task)
    return jnp.where(v.picked, _command_tracking(task, internal_state, tracking_sigma, turn_yaw_sigma), 1.0)


def pk_gate_track_steady(task: Any, internal_state: Mapping[str, Any], sigma_xy: float = 0.02, sigma_tilt: float = 0.004,
                         lift_opens: float = 0.01, tracking_sigma: float = 0.25, turn_yaw_sigma: float = 0.25) -> jax.Array:
    v = _pv(task)
    return jnp.where(v.picked, _command_tracking(task, internal_state, tracking_sigma, turn_yaw_sigma),
                     steady_value(_p(), v, sigma_xy, sigma_tilt, lift_opens))


def walk_legs(p: PickupParams, v: PickupView, told: jax.Array, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    """Return the masks of the walk out and the carry home while told to walk, [num_envs, 2]."""
    walking = told > TOLD_WALK_M_S
    out = ~v.picked & (v.reach > p.reach_radius) & walking
    home = carried_away(v, rise_clearance, carry_shift) & walking
    return jnp.stack([out, home], axis=-1)


def alternation_value(feet_over: jax.Array, stance_sigma: float, lift_h0: float, lift_sigma: float) -> jax.Array:
    low = jnp.min(feet_over, axis=-1)
    high = jnp.max(feet_over, axis=-1)
    down = jnp.exp(-jnp.square(jnp.maximum(low, 0.0) / max(stance_sigma, 1e-6)))
    up = 1.0 - jnp.exp(-jnp.square(jnp.maximum(high - lift_h0, 0.0) / max(lift_sigma, 1e-6)))
    return down * up


def alt_touchdown_step(feet_over: jax.Array, contact_prev: jax.Array, air: jax.Array, last: jax.Array, contact_m: float, swing_s: float,
                       dt: float, lift_m: float = 0.0) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return the contacts, air times, last foot, pay, touch-downs and alternated touch-downs."""
    down = feet_over <= contact_m
    contact = down if lift_m <= contact_m else jnp.where(down, True, jnp.where(feet_over > lift_m, False, contact_prev))
    touch = contact & ~contact_prev
    both = touch[:, 0] & touch[:, 1]
    other = jnp.asarray([1, 0], dtype=jnp.int32)
    alternated = touch & contact_prev[:, ::-1] & (last[:, None] == other[None, :]) & ~both[:, None]
    value = jnp.square(jnp.clip(air / swing_s, 0.0, 1.0))
    pay = jnp.sum(jnp.where(alternated, value, 0.0), axis=-1)
    new_last = jnp.where(both, -1, jnp.where(touch[:, 0], 0, jnp.where(touch[:, 1], 1, last))).astype(jnp.int32)
    new_air = jnp.where(contact, 0.0, air + dt)
    return contact, new_air.astype(jnp.float32), new_last, pay.astype(jnp.float32), touch, alternated


def alt_step_update(feet_over: jax.Array, stance_prev: jax.Array, age: jax.Array, contact_m: float,
                    dt: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    contact = feet_over <= contact_m
    alone = jnp.where(contact[:, 0] & ~contact[:, 1], 0, jnp.where(contact[:, 1] & ~contact[:, 0], 1, -1)).astype(jnp.int32)
    changed = (alone >= 0) & (alone != stance_prev)
    stance = jnp.where(alone >= 0, alone, stance_prev).astype(jnp.int32)
    new_age = jnp.where(changed, 0.0, jnp.minimum(age + dt, AS_AGE_CAP))
    return stance, new_age.astype(jnp.float32), changed


def alt_cad_update(changed: jax.Array, stance_prev: jax.Array, age_prev: jax.Array, last_d: jax.Array, dt: float) -> jax.Array:
    since = jnp.minimum(age_prev + dt, AS_AGE_CAP)
    return jnp.where(changed, jnp.where(stance_prev >= 0, since, 0.0), last_d).astype(jnp.float32)


def cadence_factor(last_d: jax.Array, cadence_s: float) -> jax.Array:
    return jnp.clip(last_d / cadence_s, 0.0, 1.0)


def move_gate(progress: jax.Array, told: jax.Array, lo: float, hi: float) -> jax.Array:
    ratio = progress / jnp.maximum(told, 1e-6)
    return jnp.where(told > 0.1, jnp.clip((ratio - lo) / (hi - lo), 0.0, 1.0), 0.0)


def pk_alt_touchdown(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    legs = internal_state[ATD_LEGS_KEY]
    return jnp.where(legs[:, 0] | legs[:, 1], internal_state[ATD_PAY_KEY], 0.0)


def pk_alternation(task: Any, internal_state: Mapping[str, Any], stance_sigma: float = 0.02, lift_h0: float = 0.01, lift_sigma: float = 0.03,
                   rise_clearance: float = 0.3, carry_shift: float = 0.5, binary: bool = False, contact_m: float = 0.02,
                   stepping: bool = False, move_lo: float = 0.2, move_hi: float = 0.4, cadence_s: float = 0.0) -> jax.Array:
    from forget_me_not.environments.jax import rewards as rewards_module

    v = _pv(task)
    told_xy = rewards_module._reward_commands(internal_state)[:, :2]
    told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
    if binary:
        contact = task.feet_heights <= contact_m
        value = (contact[:, 0] != contact[:, 1]).astype(jnp.float32)
    else:
        value = alternation_value(task.feet_heights, stance_sigma, lift_h0, lift_sigma)
    if stepping:
        if AS_AGE_KEY not in internal_state:
            raise ValueError("pk_alternation: stepping needs PickupParams.alt_step (the env's step keeps the stance foot's age)")
        if not 0.0 <= move_lo < move_hi:
            raise ValueError(f"pk_alternation: the move gate needs 0 <= move_lo < move_hi, not {move_lo}, {move_hi}")
        v_xy = rewards_module.base_lin_vel(task)[:, :2]
        progress = jnp.sum(v_xy * told_xy, axis=-1) / jnp.maximum(told, 1e-6)
        value = jnp.where(internal_state[AS_AGE_KEY] <= _p().alt_step_window_s, value, 0.0) * move_gate(progress, told, move_lo, move_hi)
        if cadence_s > 0.0:
            value = value * cadence_factor(internal_state[AS_LAST_D_KEY], cadence_s)
    elif cadence_s != 0.0:
        raise ValueError("pk_alternation: cadence_s (the cadence form) needs stepping=True")
    return jnp.where(walk_phase(_p(), v, rise_clearance, carry_shift) & (told > 0.1), value, 0.0)


def pk_track_wide(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.8, rise_clearance: float = 0.3,
                  carry_shift: float = 0.5) -> jax.Array:
    from forget_me_not.environments.jax import rewards as rewards_module

    v = _pv(task)
    d = rewards_module.tracking_xy_velocity_difference(task, internal_state)
    value = jnp.exp(-jnp.sum(d * d, axis=-1) / (sigma * sigma))
    return jnp.where(walk_phase(_p(), v, rise_clearance, carry_shift), value, 0.0)


REWARD_TERMS = {f.__name__: f for f in (sb_task, sb_free, sb_arms_free, sb_arms_walk, sb_arms_band, pk_alt_touchdown, pk_alternation, pk_track_wide, pk_reach, pk_reach_shaping, pk_setdown_shaping, pk_phase_ladder, pk_contact, pk_press, pk_steady, pk_lift, pk_hold, pk_place, pk_place_xy, pk_soft_landing, pk_release, pk_done, pk_sequence, pk_progress, pk_gate_track, pk_gate_track_steady, pk_approach, pk_stand, pk_arms_nominal,
                                        pk_arms_l2, pk_arms_pen, pk_arms_walk, pk_arms_walk_fixed, pk_arms_pose, pk_carry_l2, pk_carry_pen)}
def pk_turn_progress(task: Any, internal_state: Mapping[str, Any], max_rate: float = 1.0) -> jax.Array:
    """Return the yaw rate toward the end of the return turn while the box is held (rad/s)."""
    from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415
    from forget_me_not.environments.jax.observations import yaw_of_xyzw  # noqa: PLC0415
    from forget_me_not.environments.jax.terminations import wrap_to_pi  # noqa: PLC0415

    v = _pv(task)
    if commands_module.TURNED_KEY not in internal_state:
        from forget_me_not.environments.jax import arena_task  # noqa: PLC0415

        if arena_task.TURNING_KEY not in internal_state:
            raise ValueError("pk_turn_progress pays the return turn, so it needs the command's return_turn or the arena's turn")
        # In the arena the reward is the world yaw rate times the sign of the told yaw command
        told = internal_state.get(commands_module.WAYPOINT_COMMANDS_KEY, internal_state[commands_module.COMMANDS_KEY])[:, 2]
        rate = jnp.clip(jnp.sign(told) * task.ang_vel_world[:, 2], -max_rate, max_rate)
        turning = (internal_state[commands_module.PHASE_KEY] == 2) & internal_state[arena_task.TURNING_KEY] & v.picked & ~v.placed
        return jnp.where(turning, rate, 0.0)
    yaw = yaw_of_xyzw(task.base_quat)
    turn_sign = internal_state[commands_module.TURN_SIGN_KEY]
    heading_error = wrap_to_pi(internal_state[commands_module.CORRIDOR_HEADING_KEY] + jnp.pi - yaw)
    other_way = (heading_error * turn_sign < 0.0) & (jnp.abs(heading_error) > 0.5 * jnp.pi)
    error = jnp.where(other_way, heading_error + 2.0 * jnp.pi * turn_sign, heading_error)
    rate = jnp.clip(jnp.sign(error) * task.ang_vel_world[:, 2], -max_rate, max_rate)
    turning = (internal_state[commands_module.PHASE_KEY] == 2) & ~internal_state[commands_module.TURNED_KEY] & v.picked & ~v.placed
    return jnp.where(turning, rate, 0.0)


REWARD_TERMS[pk_grip_center.__name__] = pk_grip_center
REWARD_TERMS[pk_turn_progress.__name__] = pk_turn_progress
REWARD_TERMS[pk_unload.__name__] = pk_unload


# Termination terms: fn(view, terrain_height, **params) returns one bool per environment
def _surface_below(v: PickupView, terrain_height: Any, internal_state_free: bool = True) -> jax.Array:
    ground = terrain_height(v.box_pos[:, :2])
    return jnp.where(jnp.isfinite(ground), ground, -0.6)


def pk_dropped(view: Any, terrain_height: Any) -> jax.Array:
    v = _pv(view)
    p = _p()
    return dropped(p, v, _surface_below(v, terrain_height))


def pk_knocked(view: Any, terrain_height: Any) -> jax.Array:
    return knocked(_p(), _pv(view))


def pk_box_lost(view: Any, terrain_height: Any, margin: float = BOX_LOST_MARGIN) -> jax.Array:
    return box_lost(_pv(view), margin)


# Defaults of pk_carry_zone: box centre range in the torso frame, top margin under the camera (m)
CARRY_ZONE_DEFAULTS = {"x_min": 0.1, "x_max": 0.7, "y_max": 0.35, "top_margin": 0.0, "rise_clearance": 0.3, "carry_shift": 0.5}


def carry_zone_out(box_pos: jax.Array, box_quat_wxyz: jax.Array, half: jax.Array, torso_pos: jax.Array, torso_quat_wxyz: jax.Array,
                   camera_local: Any, x_min: float, x_max: float, y_max: float, top_margin: float, top_floor: float = 0.0) -> jax.Array:
    local = inv_rotate(torso_quat_wxyz, box_pos - torso_pos)
    camera = torso_pos + rotate(torso_quat_wxyz, jnp.broadcast_to(jnp.asarray(camera_local, dtype=box_pos.dtype), box_pos.shape))
    # Top corner: centre z plus each half side times the |z component| of its axis
    w, x, y, z = (box_quat_wxyz[:, i] for i in range(4))
    row_z = jnp.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)
    top = box_pos[:, 2] + jnp.sum(jnp.abs(row_z) * half, axis=-1)
    outside = (local[:, 0] < x_min) | (local[:, 0] > x_max) | (jnp.abs(local[:, 1]) > y_max)
    out = outside | (top > camera[:, 2] - top_margin)
    if top_floor > 0.0:
        out = out | (top < camera[:, 2] - top_floor)
    return out


def pk_carry_zone(view: Any, terrain_height: Any, x_min: float = 0.1, x_max: float = 0.7, y_max: float = 0.35, top_margin: float = 0.0,
                  rise_clearance: float = 0.3, carry_shift: float = 0.5, top_floor: float = 0.0, grace_steps: float = 0.0,
                  phases: Tuple[int, ...] | None = None, small_box_only: bool = False) -> jax.Array:
    camera_local = _ACTIVE.get("camera_local")
    if camera_local is None:
        raise ValueError("pk_carry_zone needs the head camera's mount (env.py calls pickup.activate_camera with the term configured)")
    v = _pv(view)
    quat = view.torso_quat[:, jnp.array([3, 0, 1, 2])]  # xyzw to wxyz
    out = carry_zone_out(v.box_pos, v.box_quat, v.half, view.torso_pos, quat, camera_local, x_min, x_max, y_max, top_margin, top_floor)
    on = carried_away(v, rise_clearance, carry_shift)
    if phases is not None:
        if view.command_phase is None:
            raise ValueError("pk_carry_zone with phases needs TerminationView.command_phase (env.py fills it when a term has phases)")
        in_ph = jnp.zeros(view.command_phase.shape, dtype=bool)
        for phase in tuple(phases):
            in_ph = in_ph | (view.command_phase == int(phase))
        on = on & in_ph
    if grace_steps > 0.0:
        on = on & (view.episode_length > grace_steps)
    if small_box_only:
        p = _p()
        if not (p.box_set and p.box_set_small_share > 0.0):
            raise ValueError("pk_carry_zone small_box_only ends the small box's carries beside a box set: it needs box_set_small_share > 0")
        on = on & box_set_small(p, v.half)
    return on & out


def camera_mount_local(mj_model: mujoco.MjModel, torso_body: int, camera: str = "head_depth") -> Tuple[Tuple[float, float, float], str]:
    """Return the head camera position in the torso frame and its source (model or G1 default)."""
    cam = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam >= 0:
        if int(mj_model.cam_bodyid[cam]) != int(torso_body):
            raise ValueError(f"pk_carry_zone: the camera '{camera}' is not on the torso body")
        return tuple(float(v) for v in mj_model.cam_pos[cam]), f"model camera {camera}"
    from forget_me_not.config_values.loco.g1.camera_mount import head_camera_mount

    return tuple(float(v) for v in head_camera_mount("none").position), "G1 default head camera mount (no camera in the model)"


def activate_camera(position: Sequence[float]) -> None:
    _ACTIVE["camera_local"] = tuple(float(v) for v in position)


def gait_match_mask(p: PickupParams, v: PickupView, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    if p.gait_match_carry_only:
        return carried_away(v, rise_clearance, carry_shift)
    return walk_phase(p, v, rise_clearance, carry_shift)


def walk_only_phase(p: PickupParams, v: PickupView, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    walking = walk_phase(p, v, rise_clearance, carry_shift)
    if p.home_hold_pay:
        walking = walking | home_held(p, v)
    return walking


def walk_phase(p: PickupParams, v: PickupView, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    out = ~v.picked & walk_out_far(p, v)
    return out | carried_away(v, rise_clearance, carry_shift)


def gait_quality_legs(p: PickupParams, v: PickupView, rise_clearance: float = 0.3, carry_shift: float = 0.0) -> jax.Array:
    out = ~v.picked & walk_out_far(p, v)
    home = carried_away(v, rise_clearance, carry_shift)
    if p.gq_legs == "out":
        home = jnp.zeros_like(home)
    elif p.gq_legs == "home":
        out = jnp.zeros_like(out)
    return jnp.stack([out, home], axis=-1)


def squat_zone(p: PickupParams, v: PickupView, clearance: float) -> jax.Array:
    """Return True where the robot may crouch, near the box, in the rise, at home, once placed."""
    rising = v.picked & ~v.placed & ~v.home & (v.support_gap < clearance)
    return (~v.picked & (v.reach <= p.reach_radius)) | rising | v.home | v.placed


def pk_torso_height(view: Any, terrain_height: Any, min_height: float = 0.5, squat_min_height: float = 0.3,
                    squat_clearance: float = 0.3) -> jax.Array:
    ground = terrain_height(view.torso_pos[:, :2])
    bound = jnp.where(squat_zone(_p(), _pv(view), squat_clearance), squat_min_height, min_height)
    return ((view.torso_pos[:, 2] - ground) < bound) | ~jnp.isfinite(ground)


def pk_torso_tilt(view: Any, terrain_height: Any, max_roll: float = 1.0, max_pitch: float = 1.0, squat_max_angle: float = 1.9,
                  squat_clearance: float = 0.3) -> jax.Array:
    from forget_me_not.environments.jax.terminations import torso_tilt, torso_tilt_angle

    zone = squat_zone(_p(), _pv(view), squat_clearance)
    return jnp.where(zone, torso_tilt_angle(view, terrain_height, squat_max_angle), torso_tilt(view, terrain_height, max_roll, max_pitch))


def pk_torso_height_floors(view: Any, terrain_height: Any, min_height: float = 0.5, squat_min_height: float = 0.3,
                           squat_clearance: float = 0.3, pit_level: float = -0.3) -> jax.Array:
    """Apply pk_torso_height to the lower of the ground under the torso and under either foot."""
    from forget_me_not.environments.jax.terminations import torso_height_floors

    bound = jnp.where(squat_zone(_p(), _pv(view), squat_clearance), squat_min_height, min_height)
    return torso_height_floors(view, terrain_height, bound, pit_level)


def sb_linger(view: Any, terrain_height: Any) -> jax.Array:
    v = _pv(view)
    p = _p()
    if v.sb_phase_steps is None:
        raise ValueError("sb_linger needs pickup.sb_task (the phase steps)")
    # A lifted box on the way home does not count as lingering
    return (v.sb_phase_steps.astype(jnp.float32) * PROGRESS_DT > p.sb_linger_s) & ~(v.picked & ~v.home)


TERMINATION_TERMS = {"pk_dropped": pk_dropped, "pk_knocked": pk_knocked, "pk_box_lost": pk_box_lost, "pk_torso_height": pk_torso_height,
                     "pk_torso_tilt": pk_torso_tilt, "pk_torso_height_floors": pk_torso_height_floors, "sb_linger": sb_linger,
                     "pk_carry_zone": pk_carry_zone}


# Observation terms: fn(view, internal_state) returns [num_envs, D]
def pk_box_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the privileged box centre, axes, velocity and half sizes in the pelvis yaw frame."""
    v = _pv(view)
    rel = v.rel_yaw
    clip = _p().box_obs_clip
    if clip > 0.0:
        dist = jnp.sqrt(jnp.sum(rel[:, :2] * rel[:, :2], axis=-1, keepdims=True))
        rel = jnp.concatenate([rel[:, :2] * jnp.minimum(1.0, clip / jnp.maximum(dist, 1e-6)), rel[:, 2:]], axis=-1)
    return jnp.concatenate([rel, v.axes_yaw, v.vel_yaw, v.half], axis=-1)


def pk_target_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the privileged top centre of the place target in the pelvis yaw frame."""
    return _pv(view).target_yaw


def pk_task(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the task state for the critic (picked, placed, phase, pads, clearance, tilt, mass)."""
    v = _pv(view)
    one_hot = jax.nn.one_hot(v.phase, 4)
    return jnp.concatenate([v.picked[:, None].astype(jnp.float32), v.placed[:, None].astype(jnp.float32), one_hot,
                            jnp.clip(v.pad_depth, -0.05, 0.02) * 20.0, jnp.clip(v.pad_face_gap, 0.0, 0.1) * 20.0,
                            jnp.clip(v.support_gap, -0.1, 0.5)[:, None], v.cos_tilt[:, None], v.mass[:, None] / 3.0], axis=-1)[:, :13]


def pk_pads_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return each pad centre minus its target in the box frame."""
    v = _pv(view)
    p = _p()
    target = jnp.stack([pad_target_x(p, v), v.half[:, 1] + 0.01, jnp.zeros_like(v.half[:, 1])], axis=-1)
    right = target * jnp.asarray([1.0, -1.0, 1.0])
    return jnp.concatenate([v.pad_local[:, 0] - target, v.pad_local[:, 1] - right], axis=-1)


def pk_told_once(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the box rest centre and the place target in the yaw frame of the start pose."""
    start = internal_state[START_POSE_KEY]
    rest = internal_state[REST_KEY]
    target = internal_state[TARGET_KEY]
    return jnp.concatenate([_yaw_frame(rest[:, :3] - start[:, :3], start[:, 3]), _yaw_frame(target - start[:, :3], start[:, 3])], axis=-1)


def pk_gait_score(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    return gait_score_factor(_p(), internal_state)[:, None]


def pk_pace(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if time_neutral_module.TN_P_KEY not in internal_state:
        raise ValueError("pk_pace needs pickup.time_neutral (the legs' clocks)")
    return time_neutral_module.pace_observation(internal_state)


def pk_af(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if AF_FACTOR_KEY not in internal_state:
        raise ValueError("pk_af needs pickup.arrival_factor or aag_sigma (the band's sums)")
    excess = arrival_excess(internal_state[AF_SUM_V_KEY], internal_state[AF_SUM_T_KEY], internal_state[AF_COUNT_KEY])
    return jnp.stack([jnp.clip(excess, -1.0, 2.0), internal_state[AF_FACTOR_KEY]], axis=-1)


def pk_lq(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if LAND_Q_KEY not in internal_state:
        raise ValueError("pk_lq needs pickup.land_factor_sigma (the landing factor)")
    return jnp.stack([internal_state[LAND_Q_KEY], internal_state[LAND_KEY].astype(jnp.float32)], axis=-1)


def pk_unload_u(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if UNLOAD_EMA_KEY not in internal_state or ONCE_KEYS[UNLOAD_TERM] not in internal_state:
        raise ValueError(f"{UNLOAD_OBS_TERM} needs the reward term pk_unload (the unload state and its once best)")
    return jnp.stack([internal_state[UNLOAD_U_KEY], internal_state[UNLOAD_EMA_KEY], internal_state[ONCE_KEYS[UNLOAD_TERM]]], axis=-1)


UNLOAD_OBS_TERM = "pk_unload_u"


def check_unload_obs(groups: Mapping[str, Any], spec: Any) -> None:
    named = [name for name, group in groups.items() if any(term.name == UNLOAD_OBS_TERM for term in group.terms)]
    if not named:
        return
    actor = [name for name in named if "actor" in name]
    if actor:
        raise ValueError(f"{UNLOAD_OBS_TERM}: the unload state reads the box's contact forces, a privileged critic input, never an "
                         f"actor input (groups {actor})")
    if spec is None or not getattr(spec, "unload", False):
        raise ValueError(f"{UNLOAD_OBS_TERM} needs the reward term pk_unload (the unload state)")


OBSERVATION_TERMS = {"pk_box_b": pk_box_b, "pk_target_b": pk_target_b, "pk_task": pk_task, "pk_pads_b": pk_pads_b, "pk_told_once": pk_told_once,
                     "pk_gait_score": pk_gait_score, "pk_pace": pk_pace, "pk_af": pk_af, "pk_lq": pk_lq,
                     "pk_pick_time": pk_pick_time, "pk_pick_left": pk_pick_left, UNLOAD_OBS_TERM: pk_unload_u}
OBSERVATION_DIMS = {"pk_box_b": 15, "pk_target_b": 3, "pk_task": 13, "pk_pads_b": 6, "pk_told_once": 6, "pk_gait_score": 1, "pk_pace": 4,
                    "pk_af": 2, "pk_lq": 2, "pk_pick_time": 1, "pk_pick_left": 1, UNLOAD_OBS_TERM: 3}
