import os

BUNDLE_SWITCH = "HOLOSOMA_SPEED_BUNDLE"
BUNDLE_DEFAULT = "1"
BUNDLE = ("HOLOSOMA_TXL_KV_BUFFER", "HOLOSOMA_MIRROR_TOKEN_ROWS", "HOLOSOMA_TXL_REL_SHIFT", "HOLOSOMA_ENCODER_RUNS", "HOLOSOMA_CLOSURE_ASSOCIATIVE")


TRACKING_BUNDLE_SWITCH = "HOLOSOMA_SPEED_BUNDLE_TRACKING"
TRACKING_BUNDLE = ("HOLOSOMA_SEARCH_UNROLLED", "HOLOSOMA_TXL_KV_BUFFER_SIDE_ODO", "HOLOSOMA_ODO_SPLIT_SCAN", "HOLOSOMA_ENCODER_RUNS_PER_WORLD",
             "HOLOSOMA_POSE_ASSOCIATIVE")
TRACKING_BUNDLE_CHAIN_DRAW_UNROLL = 1


# Options that are on when their own switch is unset.
DEFAULT_ON = ("HOLOSOMA_ENCODER_RUNS_PER_WORLD", "HOLOSOMA_TXL_SLOT_ORDER", "HOLOSOMA_TXL_VSUM_KERNEL")


def on(name: str) -> bool:
    """Return whether the option is on, where its own environment variable wins over its bundle."""
    value = os.environ.get(name)
    if value is not None:
        return value == "1"
    return name in DEFAULT_ON or (name in BUNDLE and bundle_on()) or (name in TRACKING_BUNDLE and tracking_bundle_on())


def tracking_bundle_on() -> bool:
    return os.environ.get(TRACKING_BUNDLE_SWITCH, "0") == "1"


def bundle_on() -> bool:
    return os.environ.get(BUNDLE_SWITCH, BUNDLE_DEFAULT) != "0"


TRACKING_BUNDLE_GRU_UNROLL = 16


def gru_unroll(configured: int) -> int:
    value = os.environ.get("HOLOSOMA_GRU_UNROLL")
    if value:
        return max(1, int(value))
    return TRACKING_BUNDLE_GRU_UNROLL if tracking_bundle_on() else int(configured)

