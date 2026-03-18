"""Registration loops and optimizer state definitions."""

from lopt.registration.loop import RegistrationResult, gradient_descent_update, run_classical_registration
from lopt.registration.state import RegistrationState

__all__ = [
    "RegistrationResult",
    "RegistrationState",
    "gradient_descent_update",
    "run_classical_registration",
]
