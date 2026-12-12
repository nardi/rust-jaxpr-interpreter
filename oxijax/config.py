"""Global settings that change how oxijax evaluates Jaxprs.

The settings are in a separate module so that each evaluation path can read them
without an import cycle.
"""

__all__ = ["Config", "config"]


class Config:
    """Contains the global oxijax settings.

    Change a setting by assignment to the attribute on `config`, for example
    `ojx.config.reference_evaluation = True`. The functions in oxijax read the settings
    at each call, so a change also applies to functions that are already compiled.
    """

    reference_evaluation: bool
    """If `True`, oxijax evaluates each Jaxpr with `jax.core.eval_jaxpr` instead of the
    Rust interpreter. The outputs are still NumPy arrays. Use this setting to compare
    results, or to run a function that contains a primitive that oxijax does not support."""

    def __init__(self) -> None:
        self.reference_evaluation = False


config = Config()
"""The settings that all oxijax functions read."""
