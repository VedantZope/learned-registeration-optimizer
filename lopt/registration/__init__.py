"""Registration loops and optimizer state definitions."""

from lopt.registration.loop import (
    RegistrationResult,
    build_learned_update_inputs,
    compose_update_recursive,
    compose_update_power,
    gradient_descent_update,
    make_handcrafted_update_rule,
    make_learned_update_rule,
    run_classical_registration,
    run_powered_learned_registration,
    run_unrolled_learned_registration,
)
from lopt.registration.state import RegistrationState

__all__ = [
    "RegistrationResult",
    "RegistrationState",
    "build_learned_update_inputs",
    "compose_update_recursive",
    "compose_update_power",
    "gradient_descent_update",
    "make_handcrafted_update_rule",
    "make_learned_update_rule",
    "run_classical_registration",
    "run_powered_learned_registration",
    "run_unrolled_learned_registration",
]
