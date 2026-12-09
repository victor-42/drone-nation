"""PX4 flight modes as seen over MAVLink (custom_mode of HEARTBEAT / MAV_CMD_DO_SET_MODE).

PX4 packs its mode into custom_mode = main_mode << 16 | sub_mode << 24 (px4_custom_mode.h).
"""
from __future__ import annotations

MAIN = {"MANUAL": 1, "ALTCTL": 2, "POSCTL": 3, "AUTO": 4, "ACRO": 5, "OFFBOARD": 6, "STABILIZED": 7}
AUTO_SUB = {"READY": 1, "TAKEOFF": 2, "LOITER": 3, "MISSION": 4, "RTL": 5, "LAND": 6, "FOLLOW_TARGET": 8,
            "PRECLAND": 9}

# user-facing names (QGroundControl wording) -> (main, sub)
MODES: dict[str, tuple[int, int]] = {
    "Manual": (1, 0),
    "Stabilized": (7, 0),
    "Altitude": (2, 0),
    "Position": (3, 0),
    "Offboard": (6, 0),
    "Takeoff": (4, 2),
    "Hold": (4, 3),
    "Mission": (4, 4),
    "Return": (4, 5),
    "Land": (4, 6),
    "Acro": (5, 0),
}
_BY_CODE = {v: k for k, v in MODES.items()}

MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128


def decode(custom_mode: int) -> tuple[int, int]:
    return (custom_mode >> 16) & 0xFF, (custom_mode >> 24) & 0xFF


def encode(main: int, sub: int = 0) -> int:
    return (main << 16) | (sub << 24)


def mode_name(custom_mode: int) -> str:
    main, sub = decode(custom_mode)
    if main != MAIN["AUTO"]:
        sub = 0
    return _BY_CODE.get((main, sub), f"main{main}/sub{sub}")


def set_mode_params(name: str) -> tuple[float, float, float]:
    """param1..3 of MAV_CMD_DO_SET_MODE for a user-facing mode name."""
    if name not in MODES:
        raise ValueError(f"unknown PX4 mode {name!r}; known: {sorted(MODES)}")
    main, sub = MODES[name]
    return float(MAV_MODE_FLAG_CUSTOM_MODE_ENABLED), float(main), float(sub)


def is_offboard(custom_mode: int) -> bool:
    return decode(custom_mode)[0] == MAIN["OFFBOARD"]
