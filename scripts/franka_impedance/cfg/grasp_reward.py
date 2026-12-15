"""Simulator-independent shared vertical-grasp reward definition."""

VERTICAL_GRASP_PROFILE = "vertical_grasp"
VERTICAL_GRASP_COEFFICIENTS = {
    "reach_weight": 0.45,
    "reach_far_mix": 0.5,
    "reach_far_decay_m": 0.20,
    "reach_near_decay_m": 0.04,
    "reach_alignment_floor": 0.20,
    "close_zone_width_m": 0.030,
    "max_gripper_width_m": 0.08,
    "open_weight": 0.10,
    "close_weight": 0.60,
    "lift_weight": 5.00,
    "lift_height_scale_m": 0.16,
    "lift_bonus": 1.50,
    "lift_bonus_height_m": 0.105,
    "bilateral_grasp_weight": 0.80,
    "per_finger_contact_weight": 0.20,
    "per_finger_shaping_threshold_n": 0.20,
    "action_cost": 0.0005,
    "completion_bonus": 150.0,
    "vertical_factor_floor": 0.10,
    "xy_drift_scale_m": 0.025,
    "xy_speed_scale_m_s": 0.08,
}
