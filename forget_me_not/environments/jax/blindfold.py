"""Blindfold option of the camera_depth term: every pixel of the depth image reads no return."""

from __future__ import annotations

from typing import Any, Dict, Mapping

PARAM = "blindfold"
# The return mode blinds from a random step of the wait on the second platform to the episode end
OFF, RETURN, ALWAYS = "off", "return", "always"
MODES = (OFF, RETURN, ALWAYS)
TERM_BLINDFOLD = 1162
PHASE_WAIT, PHASE_HOME = 1, 2
LOG_NAME = "blind_share"


def mode_of(value: Any) -> str:
    if value is None or value is False:
        return OFF
    mode = str(value)
    if mode not in MODES:
        raise ValueError(f"camera_depth {PARAM} must be one of {MODES}, got {value!r}")
    return mode


def blind_step(u: Any, wait_target: Any, xp: Any) -> Any:
    """Return the wait step at which the blindfold starts, uniform in 0 .. wait_target."""
    wait = xp.asarray(wait_target).astype(xp.int32)
    drawn = xp.floor(xp.asarray(u).astype(xp.float32) * (wait + 1).astype(xp.float32)).astype(xp.int32)
    return xp.minimum(drawn, wait)


def on_return(phase: Any, wait_steps: Any, wait_target: Any, u: Any, started_backward: Any, xp: Any) -> Any:
    """Return True from the drawn wait step on, except in episodes that started backward."""
    phase = xp.asarray(phase)
    waiting = (phase == PHASE_WAIT) & (xp.asarray(wait_steps) >= blind_step(u, wait_target, xp))
    return ((phase >= PHASE_HOME) | waiting) & ~xp.asarray(started_backward).astype(bool)


def episode_uniform(internal_state: Mapping[str, Any]) -> Any:
    import jax

    from forget_me_not.environments.jax import randomization as randomization_module

    keys = randomization_module.term_keys(internal_state[randomization_module.DR_KEY], TERM_BLINDFOLD,
                                          internal_state[randomization_module.EPISODE_INDEX_KEY])
    return jax.vmap(lambda key: jax.random.uniform(key, ()))(keys)


def on(mode: str, internal_state: Mapping[str, Any]) -> Any:
    import jax.numpy as jnp

    from forget_me_not.environments.jax import commands as commands_module
    from forget_me_not.environments.jax import randomization as randomization_module

    if mode == ALWAYS:
        return jnp.ones((internal_state[randomization_module.DR_KEY].shape[0],), dtype=bool)
    if mode != RETURN:
        raise ValueError(f"camera_depth {PARAM}: no blindfold for the mode {mode!r}")
    for key in (commands_module.PHASE_KEY, commands_module.WAIT_STEPS_KEY, commands_module.STARTED_BACKWARD_KEY):
        if key not in internal_state:
            raise ValueError(f"camera_depth {PARAM} 'return' needs the round trip's command state ('{key}' in internal_state)")
    if commands_module.WAIT_TARGET_KEY not in internal_state:
        raise ValueError(f"camera_depth {PARAM} 'return' needs the per-episode wait (the command's wait_seconds_max)")
    return on_return(internal_state[commands_module.PHASE_KEY], internal_state[commands_module.WAIT_STEPS_KEY],
                     internal_state[commands_module.WAIT_TARGET_KEY], episode_uniform(internal_state),
                     internal_state[commands_module.STARTED_BACKWARD_KEY], jnp)


def apply(params: Mapping[str, Any], internal_state: Mapping[str, Any], depth: Any) -> Any:
    """Return depth [N, H, W] with a blindfolded environment's pixels at +inf (no return)."""
    mode = mode_of(params.get(PARAM))
    if mode == OFF:
        return depth
    import jax.numpy as jnp

    if bool(params.get("rgb", False)):
        raise ValueError(f"camera_depth {PARAM}: the term reads colour too, the blindfold covers the depth image only")
    blind = on(mode, internal_state).reshape((-1,) + (1,) * (depth.ndim - 1))
    return jnp.where(blind, jnp.inf, depth)


def modes(observation_cfg: Any) -> Dict[str, str]:
    from forget_me_not.environments.jax import cameras as cameras_module

    found: Dict[str, str] = {}
    for group_cfg in observation_cfg.groups.values():
        for name, term_cfg in group_cfg.terms.items():
            if name != cameras_module.DEPTH_TERM:
                continue
            params = getattr(term_cfg, "params", None) or {}
            mode = mode_of(params.get(PARAM))
            if mode == OFF:
                continue
            sensor = str(params["sensor"])
            if found.setdefault(sensor, mode) != mode:
                raise ValueError(f"camera '{sensor}': two camera_depth terms ask for different {PARAM} modes")
    return found


def log_terms(observation_cfg: Any, internal_state: Mapping[str, Any]) -> Dict[str, Any]:
    import jax.numpy as jnp

    found = set(modes(observation_cfg).values())
    if not found:
        return {LOG_NAME: jnp.zeros(())}
    if len(found) != 1:
        raise ValueError(f"camera_depth {PARAM}: the cameras ask for different modes {sorted(found)}, one log cannot hold them")
    return {LOG_NAME: jnp.mean(on(found.pop(), internal_state).astype(jnp.float32))}
