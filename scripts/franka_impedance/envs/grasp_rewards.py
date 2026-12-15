"""Bounded grasp-and-lift rewards, one scalar per environment."""

import torch
from isaaclab.utils.math import quat_apply


from franka_impedance.cfg.grasp_reward import (
    VERTICAL_GRASP_PROFILE as VERTICAL_GRASP_PROFILE,
    VERTICAL_GRASP_COEFFICIENTS,
)


def _vertical_factor(xy_drift, ee_pose_b, xy_speed=None):
    if xy_drift is None or ee_pose_b is None:
        return 1.0
    local_z = ee_pose_b.new_tensor((0.0, 0.0, 1.0)).expand(ee_pose_b.shape[0], 3)
    ee_z = quat_apply(ee_pose_b[:, 3:7], local_z)
    align_down = (-ee_z[:, 2]).clamp(0.0, 1.0)
    c = VERTICAL_GRASP_COEFFICIENTS
    pos_tight = torch.exp(-((xy_drift / c["xy_drift_scale_m"]) ** 2))
    vel_tight = (
        1.0
        if xy_speed is None
        else torch.exp(-((xy_speed / c["xy_speed_scale_m_s"]) ** 2))
    )
    vertical_score = pos_tight * vel_tight * (align_down**2)
    floor = c["vertical_factor_floor"]
    return floor + (1.0 - floor) * vertical_score


def grasp_reward_terms(
    distance,
    clearance,
    actions,
    grasped=None,
    pad_dist=None,
    ee_pose_b=None,
    gripper_width=None,
    left_contact=None,
    right_contact=None,
    xy_drift=None,
    xy_speed=None,
):
    c = VERTICAL_GRASP_COEFFICIENTS
    if pad_dist is not None and ee_pose_b is not None:
        local_z = ee_pose_b.new_tensor((0.0, 0.0, 1.0)).expand(ee_pose_b.shape[0], 3)
        ee_z = quat_apply(ee_pose_b[:, 3:7], local_z)
        align_down = (-ee_z[:, 2]).clamp(0.0, 1.0)
        far_mix = c["reach_far_mix"]
        dist_score = far_mix * torch.exp(-pad_dist / c["reach_far_decay_m"]) + (
            1.0 - far_mix
        ) * torch.exp(-pad_dist / c["reach_near_decay_m"])
        floor = c["reach_alignment_floor"]
        reach = c["reach_weight"] * dist_score * (floor + (1.0 - floor) * align_down)
        if grasped is not None:
            reach = torch.where(grasped, c["reach_weight"], reach)
        close_cmd = (-actions[:, 7]).clamp(0.0, 1.0)
        close_zone = torch.exp(-((pad_dist / c["close_zone_width_m"]) ** 2)) * (
            align_down**2
        )
        if gripper_width is not None:
            open_frac = (gripper_width / c["max_gripper_width_m"]).clamp(0.0, 1.0)
            gripper_shaping = (
                c["open_weight"] * open_frac * (1.0 - close_zone)
                + c["close_weight"] * close_cmd * close_zone
            )
            reach = reach + gripper_shaping
    else:
        close_cmd = 1.0
        reach = 0.05 * torch.exp(-distance / 0.25)

    if pad_dist is not None:
        v_factor = _vertical_factor(xy_drift, ee_pose_b, xy_speed)
        lift_progress = (clearance / c["lift_height_scale_m"]).clamp(0.0, 1.0)
        above_bonus = c["lift_bonus"] * (clearance >= c["lift_bonus_height_m"]).float()
        lift = (c["lift_weight"] * lift_progress + above_bonus) * v_factor
        if grasped is None:
            lift *= 0.1
            contact = 0.0
        else:
            lift *= grasped.float() * close_cmd
            raw_contact = c["bilateral_grasp_weight"] * grasped.float()
            if left_contact is not None and right_contact is not None:
                threshold = c["per_finger_shaping_threshold_n"]
                raw_contact = raw_contact + c["per_finger_contact_weight"] * (
                    (left_contact > threshold).float()
                    + (right_contact > threshold).float()
                )
            contact = raw_contact * close_cmd
        action_cost = c["action_cost"] * actions.square().mean(dim=-1)
    else:
        lift = 0.15 * (clearance / 0.10).clamp(0.0, 1.0)
        if grasped is None:
            lift *= 0.1
            contact = 0.0
        else:
            lift *= grasped
            contact = 0.05 * grasped.float()
        action_cost = 0.002 * actions.square().mean(dim=-1)
    return reach, contact, lift, action_cost


def grasp_reward(
    distance,
    clearance,
    actions,
    completion,
    step_dt,
    grasped=None,
    pad_dist=None,
    ee_pose_b=None,
    gripper_width=None,
    left_contact=None,
    right_contact=None,
    xy_drift=None,
    xy_speed=None,
):
    reach, contact, lift, action_cost = grasp_reward_terms(
        distance,
        clearance,
        actions,
        grasped,
        pad_dist,
        ee_pose_b,
        gripper_width,
        left_contact,
        right_contact,
        xy_drift,
        xy_speed,
    )
    if pad_dist is not None:
        v_factor = _vertical_factor(xy_drift, ee_pose_b, xy_speed)
        return (reach + contact + lift - action_cost) + (
            VERTICAL_GRASP_COEFFICIENTS["completion_bonus"] * v_factor
        ) * completion.float()
    return step_dt * (reach + contact + lift - action_cost) + 0.5 * completion.float()
