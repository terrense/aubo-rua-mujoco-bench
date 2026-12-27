"""MuJoCo-only mobile platform. Coordinates are map metres, radians, seconds."""
from .navigation import (
    START,
    GOAL,
    APPROACH,
    HALF_EXTENTS,
    WALLS,
    WALL_HEIGHT,
    DOOR,
    CABINET,
    PEDESTAL,
    KEEP_OUT_X,
    plan_path,
    control,
    parking_margin,
    clearance,
    Route,
    prior_points,
    pose_twist,
)
from .camera import attach_camera
