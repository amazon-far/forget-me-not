import os

from holosoma.config_types.algo import PPOConfig
from holosoma.utils.helpers import get_class


def get_algorithm_class(algo_config):
    if isinstance(algo_config.config, PPOConfig) and algo_config.config.backend == "jax":
        if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        if "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ:
            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(algo_config.config.jax_memory_fraction)
        from forget_me_not.algorithms.ppo.jax_agent import JaxPPOAgent

        return JaxPPOAgent
    return get_class(algo_config._target_)
