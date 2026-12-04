"""JetRacer simulator: the RoboRacer (F1TENTH) gym with a simulated CSI camera instead of a lidar."""
from .camera import CameraConfig, CameraRenderer, TrackStyle
from .env import CameraObservationWrapper, make_env
from .jetracer_api import Racecar, SimCamera, SimRacecar, bgr8_to_jpeg
from .tracks import BUILTIN_TRACKS
from .vehicle import TT02_PARAMETERS
from .world import Faults, SimWorld

__all__ = [
    "SimWorld",
    "SimRacecar",
    "SimCamera",
    "Racecar",
    "bgr8_to_jpeg",
    "CameraConfig",
    "TrackStyle",
    "CameraRenderer",
    "Faults",
    "make_env",
    "CameraObservationWrapper",
    "BUILTIN_TRACKS",
    "TT02_PARAMETERS",
]
