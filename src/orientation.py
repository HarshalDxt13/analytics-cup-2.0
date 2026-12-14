"""Body orientation from SkillCorner body pose joints."""

import numpy as np

MIN_LATERAL_M = 0.10

TORSO_PAIRS = (("lShoulder", "rShoulder"), ("lHip", "rHip"))
ORIENTATION_JOINTS = ("lShoulder", "rShoulder", "lHip", "rHip", "nose", "lEar", "rEar")


def joint_xy(joints, name):
    """Pitch x/y of one joint, or None if missing."""
    if not joints or joints.get(name) is None:
        return None
    return np.asarray(joints[name]["xyz"][:2], dtype=float)


def unit(vector):
    """Unit vector, or None if the vector is (near) zero."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-6 else None


def facing_from_pair(left_xy, right_xy):
    """Facing direction from one left/right joint pair."""
    lateral = left_xy - right_xy
    if np.linalg.norm(lateral) < MIN_LATERAL_M:
        return None
    return unit(np.array([lateral[1], -lateral[0]]))


def torso_facing(joints):
    """Unit vector the torso faces, from shoulders and hips combined."""
    directions = []
    for left, right in TORSO_PAIRS:
        left_xy, right_xy = joint_xy(joints, left), joint_xy(joints, right)
        if left_xy is None or right_xy is None:
            continue
        direction = facing_from_pair(left_xy, right_xy)
        if direction is not None:
            directions.append(direction)
    if not directions:
        return None
    return unit(np.sum(directions, axis=0))


def head_facing(joints):
    """Unit vector the head points, from the ear midpoint to the nose."""
    nose, l_ear, r_ear = (joint_xy(joints, n) for n in ("nose", "lEar", "rEar"))
    if nose is None or l_ear is None or r_ear is None:
        return None
    return unit(nose - (l_ear + r_ear) / 2)


def mean_direction(vectors):
    """Circular mean of unit vectors; None if empty or they cancel out."""
    vectors = [v for v in vectors if v is not None]
    if not vectors:
        return None
    return unit(np.sum(vectors, axis=0))


def angle_between_deg(u, v):
    """Unsigned angle between two vectors, 0-180 degrees. NaN if either is None."""
    if u is None or v is None:
        return np.nan
    u, v = unit(u), unit(v)
    if u is None or v is None:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))))


def pose_error_cm(joints, names=ORIENTATION_JOINTS):
    """Mean SkillCorner p90 error (cm) over the joints used for orientation."""
    errors = [joints[n]["p90_mae_cm"] for n in names if joints and joints.get(n)]
    return float(np.mean(errors)) if errors else np.nan
