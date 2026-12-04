"""Import the RoboRacer (F1TENTH) gym, falling back to the copy vendored in third_party/."""
import pathlib
import sys

try:
    import f1tenth_gym  # noqa: F401  (installed with pip)
except ImportError:
    _vendored = pathlib.Path(__file__).resolve().parent.parent / "third_party" / "f1tenth_gym"
    sys.path.insert(0, str(_vendored))
    import f1tenth_gym  # noqa: F401

from f1tenth_gym.envs import F110Env  # noqa: E402
from f1tenth_gym.envs.action import LongitudinalActionType, SteerActionType  # noqa: E402
from f1tenth_gym.envs.collision_models import CollisionCheckMode  # noqa: E402
from f1tenth_gym.envs.dynamic_models import DynamicModel, VehicleParameters  # noqa: E402
from f1tenth_gym.envs.env_config import (  # noqa: E402
    ControlConfig,
    EnvConfig,
    ObservationConfig,
    SimulationConfig,
)
from f1tenth_gym.envs.lidar import LiDARConfig  # noqa: E402
from f1tenth_gym.envs.observation import ObservationType  # noqa: E402
from f1tenth_gym.envs.track import Track  # noqa: E402

__all__ = [
    "F110Env",
    "EnvConfig",
    "ControlConfig",
    "SimulationConfig",
    "ObservationConfig",
    "ObservationType",
    "LiDARConfig",
    "CollisionCheckMode",
    "DynamicModel",
    "VehicleParameters",
    "LongitudinalActionType",
    "SteerActionType",
    "Track",
]
