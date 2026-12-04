import jax.numpy as jnp

from forget_me_not.algorithms.ppo import speed_switches

SEARCH_UNROLLED_SWITCH = "HOLOSOMA_SEARCH_UNROLLED"


def searchsorted(a, v, side: str = "left"):
    method = "scan_unrolled" if speed_switches.on(SEARCH_UNROLLED_SWITCH) else "scan"
    return jnp.searchsorted(a, v, side=side, method=method)
