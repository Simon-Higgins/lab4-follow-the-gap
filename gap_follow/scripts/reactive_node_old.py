#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

import numpy as np
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped, AckermannDrive

class ReactiveFollowGap(Node):
    """ 
    Implement Wall Following on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        super().__init__('reactive_node')
        # Topics & Subs, Pubs
        lidarscan_topic = '/scan'
        drive_topic = '/drive'

        # TODO: Subscribe to LIDAR
        self.lidar_sub = self.create_subscription(LaserScan, lidarscan_topic, self.lidar_callback, qos_profile_sensor_data)
        # TODO: Publish to drive
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        self.max_range = float(self.declare_parameter('max_range', 3.0).value)       # clip far readings so the gap logic stays local
        self.bubble_radius = float(self.declare_parameter('bubble_radius', 0.4).value)   # metres around the closest point to blank out
        self.speed = float(self.declare_parameter('speed', 0.5).value) # m/s
        self.last_scan_time = self.get_clock().now()
        self.scan_watchdog = self.create_timer(0.1, self.check_scan_timeout)


    def preprocess_lidar(self, ranges):
        """ Preprocess the LiDAR scan array. Expert implementation includes:
            1.Setting each value to the mean over some window
            2.Rejecting high values (eg. > 3m)
        """
        proc = np.array(ranges, dtype=float)
        proc = np.nan_to_num(proc, nan=0.0, posinf=self.max_range) # replace NaNs with 0 and positive infinity with max_range
        proc_ranges = np.clip(proc, 0, self.max_range)  # reject high values
        return proc_ranges


    def find_max_gap(self, free_space_ranges):
        """ Return the start index & end index of the max gap in free_space_ranges
        """
        free = free_space_ranges > 0.0 # boolean array indicating free space
        best_start, best_len, start = 0, 0, None
        for idx, is_free in enumerate(free):
            # if we are in a free segment and at the end of the array 
            if is_free and start is None:
                start = idx # mark the start of a new free segment
            # if we are not in a free segment
            elif not is_free and start is not None:
                # check if the current segment is the longest so far
                if idx - start > best_len:
                    best_start, best_len = start, idx - start
                start = None
        if start is not None and len(free) - start > best_len:
            best_start, best_len = start, len(free) - start
        return best_start, best_start + best_len - 1

    
    def find_best_point(self, start_i, end_i, ranges):
        """Start_i & end_i are start and end indicies of max-gap range, respectively
        Return index of best point in ranges
	    Naive: Choose the furthest point within ranges and go there
        """
        # furthest reading in the gap
        best_range = start_i + int(np.argmax(ranges[start_i:end_i + 1]))
        return best_range


    def lidar_callback(self, data):
        """ Process each LiDAR scan as per the Follow Gap algorithm & publish an AckermannDriveStamped Message
        """
        ranges = data.ranges
        self.last_scan_time = self.get_clock().now()
        if (not ranges or not np.isfinite(data.angle_increment)
                or data.angle_increment <= 0 or not np.isfinite(data.angle_min)):
            self.publish_drive(0.0)
            return
        proc_ranges = self.preprocess_lidar(ranges)
        
        # TODO:
        #Find closest point to LiDAR
        # only consider the front 180 degrees (the rest is behind the car)
        n = len(proc_ranges)
        angles = data.angle_min + np.arange(n) * data.angle_increment
        proc_ranges[np.abs(angles) > np.pi / 2] = 0.0
        proc_ranges[proc_ranges < max(0.0, data.range_min)] = 0.0

        #Eliminate all points inside 'bubble' (set them to zero) 
        valid = np.where(proc_ranges > 0.0)[0]
        if valid.size == 0:
            self.publish_drive(0.0)
            return
        closest = valid[np.argmin(proc_ranges[valid])]
        radius_idx = int(self.bubble_radius / (proc_ranges[closest] * data.angle_increment))
        print("radius_idx:",radius_idx)
        proc_ranges[max(closest - radius_idx, 0): closest + radius_idx + 1] = 0.0

        #Find max length gap 
        start_i, end_i = self.find_max_gap(proc_ranges)        
        if end_i < start_i:
            self.publish_drive(0.0)
            return

        #Find the best point in the gap 
        best = self.find_best_point(start_i, end_i, proc_ranges)
        # Equal-distance readings should not always select the left edge.
        candidates = np.flatnonzero(
            proc_ranges[start_i:end_i + 1] == proc_ranges[best]) + start_i
        best = candidates[np.argmin(np.abs(angles[candidates]))]

        # Convert the best point index to an actual steering angle
        angle = data.angle_min + best * data.angle_increment

        self.publish_drive(self.speed, float(np.clip(angle, -0.34, 0.34)))

    def check_scan_timeout(self):
        if (self.get_clock().now() - self.last_scan_time).nanoseconds > 500_000_000:
            self.publish_drive(0.0)

    def publish_drive(self, speed, steering=0.0):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)
        self.drive_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    reactive_node = ReactiveFollowGap()
    reactive_node.get_logger().info('Follow-gap node started')
    try:
        rclpy.spin(reactive_node)
    except KeyboardInterrupt:
        pass
    finally:
        reactive_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
