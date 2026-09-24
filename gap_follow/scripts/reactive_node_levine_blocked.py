#!/usr/bin/python3
from ackermann_msgs.msg import AckermannDriveStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan
import signal
import time


class ReactiveFollowGap(Node):
    """Reactive obstacle avoidance controller."""

    def __init__(self):
        super().__init__('reactive_node')
        # Topics & Subs, Pubs
        lidarscan_topic = '/scan'
        drive_topic = '/drive'

        self.scan_sub = self.create_subscription(
            LaserScan, lidarscan_topic, self.lidar_callback, qos_profile_sensor_data
        )
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, drive_topic, 10
        )
        self.max_range = float(self.declare_parameter('max_range', 6.0).value)
        self.min_valid_range = float(
            self.declare_parameter('min_valid_range', 0.05).value
        )
        self.front_half_angle = float(
            self.declare_parameter('front_half_angle', np.pi / 2).value
        )
        self.bubble_radius = float(
            self.declare_parameter('bubble_radius', 0.45).value
        )
        self.bubble_count = int(
            self.declare_parameter('bubble_count', 1).value
        )
        self.planning_range = float(
            self.declare_parameter('planning_range', 3.0).value
        )
        self.deepest_gap_distance = float(
            self.declare_parameter('deepest_gap_distance', 2.5).value
        )
        self.simple_planning_range = float(
            self.declare_parameter('simple_planning_range', 6.0).value
        )
        self.disparity_threshold = float(
            self.declare_parameter('disparity_threshold', 0.5).value
        )
        self.max_disparity_extension_angle = float(
            self.declare_parameter(
                'max_disparity_extension_angle', np.deg2rad(60)
            ).value
        )
        self.vehicle_half_width = float(
            self.declare_parameter('vehicle_half_width', 0.16).value
        )
        self.safety_margin = float(
            self.declare_parameter('safety_margin', 0.05).value
        )
        self.min_gap_width = float(
            self.declare_parameter('min_gap_width', 0.4).value
        )
        self.max_speed = float(self.declare_parameter('max_speed', 2.0).value)
        self.min_speed = float(self.declare_parameter('min_speed', 0.4).value)
        self.turn_slowdown = float(
            self.declare_parameter('turn_slowdown', 0.65).value
        )
        self.corner_speed_reference = float(
            self.declare_parameter('corner_speed_reference', 2.0).value
        )
        self.straight_boost_angle = float(
            self.declare_parameter('straight_boost_angle', 0.10).value
        )
        self.simple_turn_slowdown = float(
            self.declare_parameter('simple_turn_slowdown', 0.35).value
        )
        self.clearance_speed_gain = float(
            self.declare_parameter('clearance_speed_gain', 0.6).value
        )
        self.clearance_half_angle = float(
            self.declare_parameter(
                'clearance_half_angle', np.deg2rad(10)
            ).value
        )
        self.target_clearance_half_angle = float(
            self.declare_parameter(
                'target_clearance_half_angle', np.deg2rad(5)
            ).value
        )
        self.target_clearance_percentile = float(
            self.declare_parameter('target_clearance_percentile', 20.0).value
        )
        self.gap_speed_near_distance = float(
            self.declare_parameter('gap_speed_near_distance', 0.6).value
        )
        self.gap_speed_low_distance = float(
            self.declare_parameter('gap_speed_low_distance', 1.2).value
        )
        self.gap_speed_medium_distance = float(
            self.declare_parameter('gap_speed_medium_distance', 2.5).value
        )
        self.gap_speed_fast_distance = float(
            self.declare_parameter('gap_speed_fast_distance', 4.5).value
        )
        self.gap_speed_low_fraction = float(
            self.declare_parameter('gap_speed_low_fraction', 0.3).value
        )
        self.gap_speed_medium_fraction = float(
            self.declare_parameter('gap_speed_medium_fraction', 0.6).value
        )
        self.diagnostics_enabled = bool(
            self.declare_parameter('diagnostics_enabled', False).value
        )
        self.max_deceleration = float(
            self.declare_parameter('max_deceleration', 1.2).value
        )
        self.max_acceleration = float(
            self.declare_parameter('max_acceleration', 0.6).value
        )
        self.steering_time_constant = float(
            self.declare_parameter('steering_time_constant', 0.06).value
        )
        self.steering_gain = float(
            self.declare_parameter('steering_gain', 1.0).value
        )
        self.steering_deadband = float(
            self.declare_parameter('steering_deadband', 0.02).value
        )
        self.max_steering_rate = float(
            self.declare_parameter('max_steering_rate', 1.0).value
        )
        self.turn_clearance_threshold = float(
            self.declare_parameter('turn_clearance_threshold', 0.08).value
        )
        self.direction_switch_threshold = float(
            self.declare_parameter('direction_switch_threshold', 0.45).value
        )
        self.direction_change_gain = float(
            self.declare_parameter('direction_change_gain', 0.50).value
        )
        self.side_correction_gain = float(
            self.declare_parameter('side_correction_gain', 0.06).value
        )
        self.min_side_correction = float(
            self.declare_parameter('min_side_correction', 0.02).value
        )
        self.max_side_correction = float(
            self.declare_parameter('max_side_correction', 0.12).value
        )
        self.corridor_raw_bearing_gain = float(
            self.declare_parameter(
                'corridor_raw_bearing_gain', 0.25
            ).value
        )
        self.full_turn_forward_distance = float(
            self.declare_parameter(
                'full_turn_forward_distance', 0.90
            ).value
        )
        self.correction_speed_limit = float(
            self.declare_parameter('correction_speed_limit', 0.65).value
        )
        self.max_lateral_accel = float(
            self.declare_parameter('max_lateral_accel', 3.0).value
        )
        self.wheelbase = float(
            self.declare_parameter('wheelbase', 0.33).value
        )
        self.use_curvature_steering = bool(
            self.declare_parameter('use_curvature_steering', False).value
        )
        self.curvature_lookahead = float(
            self.declare_parameter('curvature_lookahead', 0.65).value
        )
        self.slow_clearance = float(
            self.declare_parameter('slow_clearance', 0.75).value
        )
        self.fast_clearance = float(
            self.declare_parameter('fast_clearance', 3.0).value
        )
        self.slow_speed = float(
            self.declare_parameter('slow_speed', 0.4).value
        )
        self.side_clearance = float(
            self.declare_parameter('side_clearance', 0.30).value
        )
        self.best_point_window = int(
            self.declare_parameter('best_point_window', 9).value
        )
        self.complex_obstacle_distance = float(
            self.declare_parameter('complex_obstacle_distance', 2.0).value
        )
        self.complex_close_ratio = float(
            self.declare_parameter('complex_close_ratio', 0.35).value
        )
        self.complex_min_clusters = int(
            self.declare_parameter('complex_min_clusters', 3).value
        )
        self.complex_min_disparities = int(
            self.declare_parameter('complex_min_disparities', 4).value
        )
        self.complex_min_gaps = int(
            self.declare_parameter('complex_min_gaps', 3).value
        )
        self.complex_enter_score = int(
            self.declare_parameter('complex_enter_score', 2).value
        )
        self.complex_exit_score = int(
            self.declare_parameter('complex_exit_score', 1).value
        )
        self.complex_enter_time = float(
            self.declare_parameter('complex_enter_time', 0.08).value
        )
        self.complex_exit_time = float(
            self.declare_parameter('complex_exit_time', 0.8).value
        )
        self.simple_steering_tau = float(
            self.declare_parameter('simple_steering_tau', 0.10).value
        )
        self.complex_steering_tau = float(
            self.declare_parameter('complex_steering_tau', 0.05).value
        )
        self.simple_steering_rate = float(
            self.declare_parameter('simple_steering_rate', 4.0).value
        )
        self.complex_steering_rate = float(
            self.declare_parameter('complex_steering_rate', 6.0).value
        )
        self.max_steering = float(
            self.declare_parameter('max_steering', 0.34).value
        )
        self.stop_distance = float(
            self.declare_parameter('stop_distance', 0.45).value
        )
        self.emergency_stop_distance = float(
            self.declare_parameter('emergency_stop_distance', 0.30).value
        )
        self.scan_timeout = float(
            self.declare_parameter('scan_timeout', 1.0).value
        )
        self.recovery_speed = float(
            self.declare_parameter('recovery_speed', 0.28).value
        )
        self.recovery_min_gap_width = float(
            self.declare_parameter('recovery_min_gap_width', 0.25).value
        )
        self.min_motion_speed = float(
            self.declare_parameter('min_motion_speed', 0.28).value
        )
        self.max_invalid_run = int(
            self.declare_parameter('max_invalid_run', 3).value
        )
        self.invalid_forward_grace_frames = int(
            self.declare_parameter(
                'invalid_forward_grace_frames', 3
            ).value
        )
        values = (self.max_range, self.min_valid_range,
                  self.front_half_angle, self.bubble_radius,
                  self.planning_range, self.deepest_gap_distance,
                  self.simple_planning_range,
                  self.disparity_threshold,
                  self.max_disparity_extension_angle,
                  self.vehicle_half_width, self.safety_margin,
                  self.min_gap_width, self.max_speed, self.min_speed,
                  self.turn_slowdown, self.corner_speed_reference,
                  self.straight_boost_angle, self.simple_turn_slowdown,
                  self.clearance_speed_gain,
                  self.clearance_half_angle, self.target_clearance_half_angle,
                  self.target_clearance_percentile,
                  self.gap_speed_near_distance,
                  self.gap_speed_low_distance,
                  self.gap_speed_medium_distance,
                  self.gap_speed_fast_distance,
                  self.gap_speed_low_fraction,
                  self.gap_speed_medium_fraction,
                  self.max_deceleration, self.max_acceleration,
                  self.steering_time_constant,
                  self.steering_gain, self.steering_deadband,
                  self.max_steering_rate,
                  self.turn_clearance_threshold,
                  self.direction_switch_threshold,
                  self.direction_change_gain,
                  self.side_correction_gain,
                  self.min_side_correction,
                  self.max_side_correction,
                  self.corridor_raw_bearing_gain,
                  self.full_turn_forward_distance,
                  self.correction_speed_limit,
                  self.max_lateral_accel,
                  self.wheelbase, self.slow_clearance,
                  self.fast_clearance, self.slow_speed,
                  self.side_clearance, self.complex_obstacle_distance,
                  self.complex_close_ratio, self.complex_enter_time,
                  self.complex_exit_time, self.simple_steering_tau,
                  self.complex_steering_tau, self.simple_steering_rate,
                  self.complex_steering_rate,
                  self.max_steering, self.stop_distance,
                  self.emergency_stop_distance,
                  self.scan_timeout,
                  self.recovery_speed, self.recovery_min_gap_width,
                  self.min_motion_speed)
        if (not np.all(np.isfinite(values)) or self.max_range <= 0
                or not 0 < self.min_valid_range < self.max_range
                or not 0 < self.front_half_angle <= np.pi
                or self.bubble_radius < 0
                or self.bubble_count < 1
                or not 0 < self.planning_range <= self.max_range
                or not 0 < self.deepest_gap_distance
                <= self.planning_range
                or not self.planning_range <= self.simple_planning_range
                <= self.max_range
                or self.disparity_threshold < 0
                or not 0 < self.max_disparity_extension_angle
                <= self.front_half_angle
                or self.vehicle_half_width <= 0 or self.safety_margin < 0
                or self.min_gap_width < 0
                or not 0 < self.min_speed <= self.max_speed
                or not 0 <= self.turn_slowdown <= 1
                or self.corner_speed_reference < 0
                or self.corner_speed_reference > self.max_speed
                or self.straight_boost_angle <= 0
                or not 0 <= self.simple_turn_slowdown <= 1
                or self.clearance_speed_gain <= 0
                or not 0 < self.clearance_half_angle <= self.front_half_angle
                or not 0 < self.target_clearance_half_angle
                <= self.front_half_angle
                or not 0 <= self.target_clearance_percentile <= 100
                or not self.stop_distance < self.gap_speed_near_distance
                or not self.gap_speed_near_distance
                < self.gap_speed_low_distance
                or not self.gap_speed_low_distance
                < self.gap_speed_medium_distance
                or not self.gap_speed_medium_distance
                < self.gap_speed_fast_distance <= self.max_range
                or not 0 < self.gap_speed_low_fraction
                < self.gap_speed_medium_fraction < 1
                or self.max_deceleration <= 0
                or self.max_acceleration <= 0
                or self.steering_time_constant < 0
                or not 0 < self.steering_gain <= 1
                or self.steering_deadband < 0
                or self.max_steering_rate <= 0
                or self.turn_clearance_threshold < 0
                or self.direction_switch_threshold
                < self.turn_clearance_threshold
                or not 0 < self.direction_change_gain <= 1
                or self.side_correction_gain <= 0
                or not 0 <= self.min_side_correction
                <= self.max_side_correction <= self.max_steering
                or not 0 < self.corridor_raw_bearing_gain <= 1
                or not self.emergency_stop_distance
                < self.full_turn_forward_distance <= self.max_range
                or not 0 < self.correction_speed_limit <= self.max_speed
                or self.max_lateral_accel <= 0 or self.wheelbase <= 0
                or self.curvature_lookahead <= 0
                or not self.stop_distance < self.slow_clearance
                or not self.slow_clearance < self.fast_clearance
                or self.fast_clearance > self.max_range
                or not self.min_motion_speed <= self.slow_speed
                <= self.max_speed
                or self.side_clearance < 0
                or not 0 < self.complex_obstacle_distance <= self.max_range
                or not 0 <= self.complex_close_ratio <= 1
                or self.complex_min_clusters < 1
                or self.complex_min_disparities < 1
                or self.complex_min_gaps < 1
                or not 1 <= self.complex_enter_score <= 4
                or not 0 <= self.complex_exit_score
                < self.complex_enter_score
                or self.complex_enter_time < 0 or self.complex_exit_time < 0
                or self.simple_steering_tau < 0
                or self.complex_steering_tau < 0
                or self.simple_steering_rate <= 0
                or self.complex_steering_rate <= 0
                or self.max_steering <= 0 or self.stop_distance < 0
                or not 0 <= self.emergency_stop_distance
                < self.stop_distance
                or self.scan_timeout <= 0
                or not 0 < self.recovery_speed <= self.max_speed
                or not 0 < self.recovery_min_gap_width <= self.min_gap_width
                or not 0 < self.min_motion_speed <= self.recovery_speed
                or self.max_invalid_run < 0
                or self.invalid_forward_grace_frames < 0
                or self.best_point_window < 1):
            raise ValueError('Invalid controller parameters')
        now = self.get_clock().now()
        self.last_scan_time = now
        self.last_control_time = now
        self.control_mode = 'simple'
        self.mode_candidate_since_ns = None
        self.last_steering = 0.0
        self.last_target_side = 0
        self.last_speed = 0.0
        self.last_valid_forward_clearance = None
        self.invalid_forward_frames = 0
        self.last_control_time_ns = None
        self.last_diagnostic_time_ns = None
        self.scan_watchdog = self.create_timer(0.1, self.check_scan_timeout)

    def preprocess_lidar(self, ranges):
        """Keep obstacles visible while bounding unusable and distant readings."""
        proc_ranges = np.asarray(ranges, dtype=np.float64).copy()
        proc_ranges[np.isnan(proc_ranges) | (proc_ranges <= 0)] = 0.0
        proc_ranges[np.isposinf(proc_ranges)] = self.max_range
        proc_ranges[np.isneginf(proc_ranges)] = 0.0
        np.minimum(proc_ranges, self.max_range, out=proc_ranges)
        # The SICK driver reports occasional 0.002 m returns while advertising
        # range_min=0.0.  Treat these physically impossible measurements as
        # invalid before disparity extension can inflate them across the scan.
        proc_ranges[proc_ranges < self.min_valid_range] = 0.0
        invalid = proc_ranges <= 0
        changes = np.diff(
            np.concatenate(([False], invalid, [False])).astype(int)
        )
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends):
            if (end - start <= self.max_invalid_run and start > 0
                    and end < len(proc_ranges)):
                proc_ranges[start:end] = np.linspace(
                    proc_ranges[start - 1], proc_ranges[end],
                    end - start + 2,
                )[1:-1]
        return proc_ranges

    def apply_safety_bubble(self, ranges, angle_increment,
                            planning_limit=None):
        """Zero rays that pass within bubble_radius of the closest obstacle."""
        free_ranges = np.asarray(ranges, dtype=np.float64).copy()
        valid = np.flatnonzero(np.isfinite(free_ranges) & (free_ranges > 0))
        if valid.size == 0:
            return free_ranges

        # Baseline FTG bubble used for the verified 42--45 second laps.
        original = free_ranges.copy()
        padded = np.pad(original, 1, constant_values=np.inf)
        local_minima = valid[
            (original[valid] <= padded[valid])
            & (original[valid] <= padded[valid + 2])
        ]
        order = local_minima[np.argsort(original[local_minima])]
        covered = np.zeros(len(free_ranges), dtype=bool)
        bubbles = 0
        for closest_index in order:
            if covered[closest_index]:
                continue
            closest_distance = float(original[closest_index])
            if closest_distance >= self.max_range:
                break
            half_angle = min(
                self.max_disparity_extension_angle,
                np.arcsin(min(1.0, self.bubble_radius / closest_distance)),
            )
            half_width = int(np.ceil(half_angle / angle_increment))
            start = max(0, int(closest_index) - half_width)
            end = min(len(free_ranges), int(closest_index) + half_width + 1)
            free_ranges[start:end] = 0.0
            covered[start:end] = True
            bubbles += 1
            if bubbles >= self.bubble_count:
                break
        return free_ranges

    def extend_disparities(self, ranges, angle_increment):
        """Inflate obstacles by copying each near edge over its far side."""
        extended = np.asarray(ranges, dtype=np.float64).copy()
        if extended.size < 2:
            return extended

        # Detect edges from the unmodified scan, then overwrite only farther
        # readings. Positive virtual ranges avoid false no-gap frames.
        original = extended.copy()
        left = original[:-1]
        right = original[1:]
        disparities = np.flatnonzero(
            (left > 0)
            & (right > 0)
            & (np.abs(left - right) >= self.disparity_threshold)
        )
        clearance_width = self.vehicle_half_width + self.safety_margin
        for index in disparities:
            if left[index] < right[index]:
                near_distance = float(left[index])
                first_far = index + 1
                half_angle = min(
                    self.max_disparity_extension_angle,
                    np.arcsin(min(1.0, clearance_width / near_distance)),
                )
                ray_count = int(np.ceil(half_angle / angle_increment))
                end = min(len(extended), first_far + ray_count)
                extended[first_far:end] = np.minimum(
                    extended[first_far:end], near_distance
                )
            else:
                near_distance = float(right[index])
                first_far = index
                half_angle = min(
                    self.max_disparity_extension_angle,
                    np.arcsin(min(1.0, clearance_width / near_distance)),
                )
                ray_count = int(np.ceil(half_angle / angle_increment))
                start = max(0, first_far - ray_count + 1)
                extended[start:first_far + 1] = np.minimum(
                    extended[start:first_far + 1], near_distance
                )
        return extended

    @staticmethod
    def count_true_runs(mask):
        """Count contiguous true regions in a Boolean array."""
        mask = np.asarray(mask, dtype=bool)
        if mask.size == 0:
            return 0
        return int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))

    @staticmethod
    def count_separated_indices(indices, separation=4):
        """Count groups of nearby event indices as one physical feature."""
        indices = np.asarray(indices, dtype=int)
        if indices.size == 0:
            return 0
        return 1 + int(np.count_nonzero(np.diff(indices) > separation))

    def environment_complexity(self, ranges, angles, angle_increment):
        """Return a robust obstacle-complexity score and its components."""
        front_mask = np.abs(angles) <= self.front_half_angle
        front = np.asarray(ranges[front_mask], dtype=np.float64)
        valid = front > 0
        if not np.any(valid):
            return 4, {
                'close_ratio': 1.0,
                'clusters': self.complex_min_clusters,
                'disparities': self.complex_min_disparities,
                'gaps': self.complex_min_gaps,
            }

        close = valid & (front < self.complex_obstacle_distance)
        close_ratio = float(np.count_nonzero(close) / np.count_nonzero(valid))
        clusters = self.count_true_runs(close)
        disparity_indices = np.flatnonzero(
            (front[:-1] > 0)
            & (front[1:] > 0)
            & (np.abs(np.diff(front)) >= self.disparity_threshold)
        )
        disparities = self.count_separated_indices(disparity_indices)

        planning = np.zeros_like(ranges, dtype=np.float64)
        planning[front_mask] = np.minimum(
            ranges[front_mask], self.planning_range
        )
        extended = self.extend_disparities(planning, angle_increment)
        masked = self.apply_safety_bubble(
            extended, angle_increment, self.planning_range
        )
        gaps = len(self.find_gaps(masked))
        score = sum((
            close_ratio >= self.complex_close_ratio,
            clusters >= self.complex_min_clusters,
            disparities >= self.complex_min_disparities,
            gaps >= self.complex_min_gaps,
        ))
        return int(score), {
            'close_ratio': close_ratio,
            'clusters': clusters,
            'disparities': disparities,
            'gaps': gaps,
        }

    def update_control_mode(self, score, now_ns):
        """Apply asymmetric time hysteresis to the simple/complex mode."""
        if self.control_mode == 'simple':
            evidence = score >= self.complex_enter_score
            hold_time = self.complex_enter_time
            next_mode = 'complex'
        else:
            evidence = score <= self.complex_exit_score
            hold_time = self.complex_exit_time
            next_mode = 'simple'

        if not evidence:
            self.mode_candidate_since_ns = None
            return False
        if self.mode_candidate_since_ns is None:
            self.mode_candidate_since_ns = now_ns
            return False
        elapsed = (now_ns - self.mode_candidate_since_ns) * 1e-9
        if elapsed < hold_time:
            return False
        self.control_mode = next_mode
        self.mode_candidate_since_ns = None
        self.get_logger().info(f'Control mode: {self.control_mode}')
        return True

    def find_max_gap(self, free_space_ranges):
        """Return inclusive indices of the longest positive run, or (0, -1)."""
        gaps = self.find_gaps(free_space_ranges)
        if not gaps:
            return 0, -1

        center = (len(free_space_ranges) - 1) / 2
        return max(
            gaps,
            key=lambda gap: (
                gap[1] - gap[0] + 1,
                -abs((gap[0] + gap[1]) / 2 - center),
            ),
        )

    def find_gaps(self, free_space_ranges):
        """Return inclusive index pairs for all positive runs."""
        free = np.asarray(free_space_ranges) > 0
        changes = np.diff(
            np.concatenate(([False], free, [False])).astype(int)
        )
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        return [(int(start), int(end - 1))
                for start, end in zip(starts, ends)]

    @staticmethod
    def gap_width(start_i, end_i, ranges, angle_increment):
        """Estimate a gap's chord width from its median usable depth."""
        gap = np.asarray(ranges[start_i:end_i + 1], dtype=np.float64)
        if gap.size == 0:
            return 0.0
        depth = min(2.0, float(np.median(gap)))
        angle = min((end_i - start_i + 1) * angle_increment, np.pi)
        return float(2 * depth * np.sin(angle / 2))

    def find_drivable_gap(self, free_space_ranges, angle_increment):
        """Choose the physically widest gap that can fit the vehicle."""
        candidates = [
            gap for gap in self.find_gaps(free_space_ranges)
            if self.gap_width(*gap, free_space_ranges, angle_increment)
            >= self.min_gap_width
        ]
        if not candidates:
            return 0, -1
        center = (len(free_space_ranges) - 1) / 2
        return max(
            candidates,
            key=lambda gap: (
                gap[1] - gap[0] + 1,
                self.gap_width(*gap, free_space_ranges, angle_increment),
                -abs((gap[0] + gap[1]) / 2 - center),
            ),
        )

    def find_recovery_gap(self, free_space_ranges, angle_increment):
        """Choose the widest residual gap for a low-speed escape."""
        gaps = self.find_gaps(free_space_ranges)
        if not gaps:
            return 0, -1
        center = (len(free_space_ranges) - 1) / 2
        return max(
            gaps,
            key=lambda gap: (
                self.gap_width(
                    *gap, free_space_ranges, angle_increment
                ),
                gap[1] - gap[0] + 1,
                -abs((gap[0] + gap[1]) / 2 - center),
            ),
        )

    def find_best_point(self, start_i, end_i, ranges):
        """Follow the center of the deepest saturated region (Tweak 4)."""
        gap = np.asarray(ranges[start_i:end_i + 1], dtype=np.float64)
        if gap.size == 0:
            return None

        # Saturating long returns makes all sufficiently deep rays equivalent.
        # This prevents the target from chasing individual maximum-range rays.
        capped = np.minimum(gap, self.deepest_gap_distance)
        window = min(self.best_point_window, capped.size)
        if window % 2 == 0:
            window -= 1
        window = max(1, window)
        smoothed = np.convolve(
            capped, np.ones(window) / window, mode='same'
        )
        deepest = float(np.max(smoothed))
        if deepest <= 0:
            return None

        deep_mask = smoothed >= 0.95 * deepest
        deep_regions = self.find_gaps(deep_mask.astype(np.float64))
        if not deep_regions:
            return start_i + int(np.argmax(smoothed))

        midpoint = (gap.size - 1) / 2
        deepest_start, deepest_end = max(
            deep_regions,
            key=lambda region: (
                region[1] - region[0] + 1,
                -abs((region[0] + region[1]) / 2 - midpoint),
            ),
        )
        return start_i + (deepest_start + deepest_end) // 2

    def measure_target_clearance(self, ranges, start_i, end_i, target_i,
                                 angle_increment):
        """Measure robust clearance around the selected direction in its gap."""
        half_width = max(1, int(np.ceil(
            self.target_clearance_half_angle / angle_increment
        )))
        window_start = max(start_i, target_i - half_width)
        window_end = min(end_i, target_i + half_width)
        window = np.asarray(
            ranges[window_start:window_end + 1], dtype=np.float64
        )
        valid = window[np.isfinite(window) & (window > 0)]
        if valid.size == 0:
            return 0.0
        return float(np.percentile(
            valid, self.target_clearance_percentile
        ))

    def stabilize_target_bearing(self, target_bearing, ranges, angles):
        """Use side-clearance hysteresis to prevent target chatter."""
        side_min_angle = max(self.clearance_half_angle, np.deg2rad(15.0))
        left = np.asarray(ranges[
            (angles >= side_min_angle) & (angles <= self.front_half_angle)
        ])
        right = np.asarray(ranges[
            (angles <= -side_min_angle) & (angles >= -self.front_half_angle)
        ])
        left = left[left > 0]
        right = right[right > 0]
        if left.size == 0 or right.size == 0:
            return target_bearing, False, 0.0

        # A robust low percentile sees nearby walls without following one ray.
        clearance_difference = float(
            np.percentile(left, 35) - np.percentile(right, 35)
        )
        if abs(clearance_difference) < self.turn_clearance_threshold:
            return 0.0, False, clearance_difference

        desired_side = 1 if clearance_difference > 0 else -1
        changing_side = (
            self.last_target_side != 0
            and desired_side != self.last_target_side
        )
        if (changing_side
                and abs(clearance_difference)
                < self.direction_switch_threshold):
            desired_side = self.last_target_side
            changing_side = False

        self.last_target_side = desired_side
        # A sign-only correction is too weak when the raw gap target happens
        # to be nearly straight ahead.  Enforce a correction proportional to
        # the measured side-clearance imbalance while retaining the raw FTG
        # bearing whenever it already asks for a stronger turn.
        correction = float(np.clip(
            self.side_correction_gain * (
                abs(clearance_difference) - self.turn_clearance_threshold
            ),
            self.min_side_correction,
            self.max_side_correction,
        ))
        front = np.asarray(ranges[
            np.abs(angles) <= self.clearance_half_angle
        ])
        front = front[front > 0]
        front_clearance = (
            float(np.percentile(front, 10)) if front.size else 0.0
        )
        if front_clearance > self.full_turn_forward_distance:
            # In a corridor, use a small proportional centering correction.
            # Do not mirror a large raw gap bearing to the opposite side.
            correction = min(
                self.max_side_correction,
                max(
                    correction,
                    self.corridor_raw_bearing_gain * abs(target_bearing),
                ),
            )
            stable_bearing = desired_side * correction
        else:
            # A genuine frontal corner still needs the full FTG turn angle.
            stable_bearing = desired_side * max(
                abs(target_bearing), correction
            )
        return stable_bearing, changing_side, clearance_difference

    def calculate_gap_speed(self, target_clearance):
        """Map clearance in the selected gap to speed, as recommended in L05."""
        low_speed = max(
            self.min_speed, self.gap_speed_low_fraction * self.max_speed
        )
        medium_speed = max(
            low_speed, self.gap_speed_medium_fraction * self.max_speed
        )
        return float(np.interp(
            target_clearance,
            [
                self.stop_distance,
                self.gap_speed_near_distance,
                self.gap_speed_low_distance,
                self.gap_speed_medium_distance,
                self.gap_speed_fast_distance,
            ],
            [
                self.recovery_speed,
                self.min_speed,
                low_speed,
                medium_speed,
                self.max_speed,
            ],
        ))

    def calculate_turn_speed(self, steering):
        """Keep proven corner speeds while allowing a smooth straight boost."""
        reference = self.corner_speed_reference
        if reference <= 0:
            reference = self.max_speed
        normalized_turn = min(1.0, abs(steering) / self.max_steering)
        corner_speed = max(
            self.min_speed,
            reference * (1.0 - self.turn_slowdown * normalized_turn),
        )
        straight_boost = (self.max_speed - reference) * np.exp(
            -(abs(steering) / self.straight_boost_angle) ** 2
        )
        return float(min(self.max_speed, corner_speed + straight_boost))

    def calculate_forward_speed_limit(self, forward_clearance):
        """Brake progressively and stop before a frontal collision."""
        if forward_clearance <= self.emergency_stop_distance:
            return 0.0
        return float(np.interp(
            forward_clearance,
            [
                self.emergency_stop_distance,
                self.stop_distance,
                self.slow_clearance,
                self.fast_clearance,
            ],
            [0.0, self.recovery_speed, self.slow_speed, self.max_speed],
        ))

    @staticmethod
    def find_gap_center(start_i, end_i, ranges):
        """Return the center ray of a stable simple-mode gap."""
        if end_i < start_i or len(ranges) == 0:
            return None
        return (start_i + end_i) // 2

    def filter_steering(self, target, now_ns, complex_mode):
        """Smooth mode transitions and limit scan-to-scan steering changes."""
        if self.last_control_time_ns is None:
            self.last_control_time_ns = now_ns
            self.last_steering = float(target)
            return self.last_steering

        dt = max(0.0, (now_ns - self.last_control_time_ns) * 1e-9)
        self.last_control_time_ns = now_ns
        tau = (
            self.complex_steering_tau
            if complex_mode else self.simple_steering_tau
        )
        rate = (
            self.complex_steering_rate
            if complex_mode else self.simple_steering_rate
        )
        alpha = 1.0 if tau <= 0 else 1.0 - np.exp(-dt / tau)
        filtered_target = (
            self.last_steering + alpha * (target - self.last_steering)
        )
        max_change = rate * dt
        steering = self.last_steering + np.clip(
            filtered_target - self.last_steering,
            -max_change,
            max_change,
        )
        self.last_steering = float(np.clip(
            steering, -self.max_steering, self.max_steering
        ))
        return self.last_steering

    def apply_side_guard(self, steering, ranges, angles):
        """Reject a turn toward a dangerously close front-side wall."""
        side_min_angle = max(self.clearance_half_angle, np.deg2rad(15.0))
        if steering > 0:
            side = ranges[
                (angles >= side_min_angle)
                & (angles <= self.front_half_angle)
            ]
        elif steering < 0:
            side = ranges[
                (angles <= -side_min_angle)
                & (angles >= -self.front_half_angle)
            ]
        else:
            return steering, False
        valid_side = side[side > 0]
        blocked = (
            valid_side.size > 0
            and float(np.percentile(valid_side, 20)) < self.side_clearance
        )
        return (0.0, True) if blocked else (steering, False)

    def calculate_speed(self, steering, clearance, recovering=False,
                        side_blocked=False, complex_mode=True):
        """Combine piecewise, braking, and lateral-acceleration speed limits."""
        if clearance <= self.stop_distance:
            return 0.0

        distance_speed = float(np.interp(
            clearance,
            [self.stop_distance, self.slow_clearance, self.fast_clearance],
            [self.min_motion_speed, self.slow_speed, self.max_speed],
        ))
        clearance_margin = clearance - self.stop_distance
        braking_speed = float(np.sqrt(
            2 * self.max_deceleration * clearance_margin
        ))
        tangent = abs(np.tan(steering))
        if tangent > 1e-6:
            cornering_speed = float(np.sqrt(
                self.max_lateral_accel * self.wheelbase / tangent
            ))
        else:
            cornering_speed = self.max_speed
        slowdown = (
            self.turn_slowdown
            if complex_mode else self.simple_turn_slowdown
        )
        turn_factor = (
            1.0
            - slowdown * abs(steering) / self.max_steering
        )
        if recovering:
            steering_speed = self.recovery_speed
        else:
            steering_speed = max(
                self.min_speed, self.max_speed * turn_factor
            )
        speed = min(
            self.max_speed,
            distance_speed,
            braking_speed,
            cornering_speed,
            steering_speed,
        )
        if side_blocked:
            speed = min(speed, self.slow_speed)
        return 0.0 if speed < self.min_motion_speed else speed

    def lidar_callback(self, data):
        """Process a LiDAR scan and publish a drive command."""
        if (not data.ranges or not np.isfinite(data.angle_min)
                or not np.isfinite(data.angle_increment)
                or data.angle_increment <= 0):
            self.publish_stop()
            return
        self.last_scan_time = self.get_clock().now()

        all_ranges = self.preprocess_lidar(data.ranges)
        proc_ranges = all_ranges.copy()
        angles = (
            data.angle_min
            + np.arange(len(proc_ranges)) * data.angle_increment
        )
        proc_ranges[np.abs(angles) > self.front_half_angle] = 0.0
        if np.isfinite(data.range_min) and data.range_min > 0:
            proc_ranges[proc_ranges < data.range_min] = 0.0

        # Lecture Tweak 2: saturate distant returns and expand every depth
        # disparity by the vehicle half-width plus a safety margin.
        planning_ranges = np.minimum(
            proc_ranges, self.deepest_gap_distance
        )
        free_ranges = self.extend_disparities(
            planning_ranges, data.angle_increment
        )
        fallback_start, fallback_end = self.find_max_gap(free_ranges)
        if fallback_end < fallback_start:
            self.publish_stop()
            return

        # Disparity extension already inflates obstacles by the vehicle
        # width, so every remaining ray represents point-robot free space.
        start_i, end_i = fallback_start, fallback_end
        recovering = False

        best_index = self.find_best_point(start_i, end_i, free_ranges)
        if best_index is None:
            self.publish_stop()
            return
        target_clearance = self.measure_target_clearance(
            proc_ranges,
            start_i,
            end_i,
            best_index,
            data.angle_increment,
        )
        target_bearing = float(angles[best_index])
        target_bearing, changing_side, clearance_difference = (
            self.stabilize_target_bearing(
                target_bearing, all_ranges, angles
            )
        )
        if changing_side:
            target_bearing *= self.direction_change_gain
        if self.use_curvature_steering:
            # Pure-pursuit/bicycle-model steering.  Use a fixed lookahead
            # distance so a far LiDAR return cannot make the turn too weak.
            curvature = (
                2.0 * np.sin(target_bearing) / self.curvature_lookahead
            )
            steering = float(np.arctan(self.wheelbase * curvature))
        else:
            # Verified baseline: direct target-bearing steering.
            steering = target_bearing
        # Lecture Tweak 3: if the wall on the turning side is too close,
        # stop increasing the turn and continue straight.
        steering, side_blocked = self.apply_side_guard(
            steering, all_ranges, angles
        )
        # The raw gap bearing changes from scan to scan and is too aggressive
        # for the physical steering servo. Reduce its gain, ignore tiny
        # left/right corrections, then smooth and rate-limit the command.
        steering *= self.steering_gain
        if abs(steering) < self.steering_deadband:
            steering = 0.0
        steering = float(np.clip(
            steering, -self.max_steering, self.max_steering
        ))
        now = self.get_clock().now()
        previous_steering = self.last_steering
        elapsed = min(
            0.1,
            max(0.0, (now - self.last_control_time).nanoseconds / 1e9),
        )
        if self.steering_time_constant > 0 and elapsed > 0:
            alpha = 1.0 - np.exp(-elapsed / self.steering_time_constant)
            steering = float(
                self.last_steering + alpha * (steering - self.last_steering)
            )
        max_change = self.max_steering_rate * elapsed
        steering = float(
            self.last_steering + np.clip(
                steering - self.last_steering,
                -max_change,
                max_change,
            )
        )
        self.last_control_time = now
        self.last_steering = steering

        forward = proc_ranges[np.abs(angles) <= self.clearance_half_angle]
        if forward.size == 0:
            self.publish_stop()
            return
        valid_forward = forward[forward > 0]
        if valid_forward.size < max(1, len(forward) // 2):
            self.invalid_forward_frames += 1
            if (self.last_valid_forward_clearance is None
                    or self.invalid_forward_frames
                    > self.invalid_forward_grace_frames):
                self.publish_stop()
                return
            # Hold the most recent robust clearance for a few frames so an
            # isolated invalid scan cannot create stop-go oscillation.
            forward_clearance = self.last_valid_forward_clearance
        else:
            self.invalid_forward_frames = 0
            forward_clearance = float(np.percentile(valid_forward, 10))
            self.last_valid_forward_clearance = forward_clearance
        preferred_speed = self.calculate_turn_speed(steering)
        gap_speed = self.calculate_gap_speed(target_clearance)
        forward_speed = self.calculate_forward_speed_limit(
            forward_clearance
        )
        if recovering:
            preferred_speed = self.recovery_speed
        speed = min(preferred_speed, gap_speed, forward_speed)
        # Commands below the measured physical breakaway speed do not move
        # this chassis.  Publish a definite stop instead of heating the motor
        # and creating an unpredictable stop-start cycle.
        if 0 < speed < self.min_motion_speed:
            speed = 0.0
        if speed <= 0:
            self.last_speed = 0.0
        else:
            steering_change = abs(steering - previous_steering)
            if changing_side:
                # Never accelerate on the same frame that reverses steering.
                speed = min(speed, self.last_speed)
            if changing_side or steering_change > 0.03:
                speed = min(speed, self.correction_speed_limit)

            # Limit longitudinal acceleration independently of noisy gap
            # changes. Deceleration remains faster, while emergency stops
            # above still bypass this filter by setting speed to zero.
            lower = max(0.0, self.last_speed - self.max_deceleration * elapsed)
            upper = self.last_speed + self.max_acceleration * elapsed
            self.last_speed = float(np.clip(speed, lower, upper))
            speed = (
                self.last_speed
                if self.last_speed >= self.min_motion_speed
                else 0.0
            )

        if (self.diagnostics_enabled
                and (self.last_diagnostic_time_ns is None
                     or now.nanoseconds - self.last_diagnostic_time_ns
                     >= 1_000_000_000)):
            self.last_diagnostic_time_ns = now.nanoseconds
            self.get_logger().info(
                'FTG_DIAG '
                f'forward={forward_clearance:.3f} '
                f'target={target_clearance:.3f} '
                f'side_delta={clearance_difference:.3f} '
                f'side_blocked={side_blocked} '
                f'mode={"curvature" if self.use_curvature_steering else "bearing"} '
                f'turn_limit={preferred_speed:.3f} '
                f'gap_limit={gap_speed:.3f} '
                f'forward_limit={forward_speed:.3f} '
                f'speed={speed:.3f} steering={steering:.3f}'
            )
        self.publish_drive(speed, steering)

    def check_scan_timeout(self):
        elapsed = (self.get_clock().now() - self.last_scan_time).nanoseconds
        if elapsed > self.scan_timeout * 1e9:
            self.publish_stop()

    def publish_drive(self, speed, steering):
        drive = AckermannDriveStamped()
        drive.header.stamp = self.get_clock().now().to_msg()
        drive.drive.speed = float(speed)
        drive.drive.steering_angle = float(steering)
        self.drive_pub.publish(drive)

    def publish_stop(self):
        # Keep the current steering position while stopped. Returning the
        # servo instantly to zero bypasses the steering-rate limiter and
        # causes a sharp twitch when the next valid scan arrives.
        self.last_speed = 0.0
        self.publish_drive(0.0, self.last_steering)


def main(args=None):
    # Handle normal terminal close ourselves so the ROS context remains alive
    # long enough to publish an explicit stop command before shutdown.
    def request_stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, request_stop)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    reactive_node = ReactiveFollowGap()
    reactive_node.get_logger().info('Follow Gap Initialized')
    try:
        rclpy.spin(reactive_node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                for _ in range(5):
                    reactive_node.publish_stop()
                    time.sleep(0.02)
            reactive_node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            # A launch service may forward the same SIGINT more than once.
            pass


if __name__ == '__main__':
    main()
