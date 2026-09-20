#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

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
        self.lidar_sub = self.create_subscription(LaserScan, lidarscan_topic, self.lidar_callback, 10)
        # TODO: Publish to drive
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        self.max_range = 3.0       # clip far readings so the gap logic stays local
        self.bubble_radius = 0.4   # metres around the closest point to blank out
        self.speed = 3.5 # unit: m/s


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
        proc_ranges = self.preprocess_lidar(ranges)
        
        # TODO:
        #Find closest point to LiDAR
        # only consider the front 180 degrees (the rest is behind the car)
        n = len(proc_ranges)
        lo = int((-np.pi / 2 - data.angle_min) / data.angle_increment)
        hi = int((np.pi / 2 - data.angle_min) / data.angle_increment)
        proc_ranges[:lo] = 0.0
        proc_ranges[hi:] = 0.0

        #Eliminate all points inside 'bubble' (set them to zero) 
        valid = np.where(proc_ranges > 0.0)[0]
        closest = valid[np.argmin(proc_ranges[valid])]
        radius_idx = int(self.bubble_radius / (proc_ranges[closest] * data.angle_increment))
        proc_ranges[max(closest - radius_idx, 0): closest + radius_idx + 1] = 0.0

        #Find max length gap 
        start_i, end_i = self.find_max_gap(proc_ranges)        

        #Find the best point in the gap 
        best = self.find_best_point(start_i, end_i, proc_ranges)

        # Convert the best point index to an actual steering angle
        angle = data.angle_min + best * data.angle_increment

        #Publish Drive message
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = float(np.clip(angle, -0.4, 0.4))
        msg.drive.speed = self.speed
        self.drive_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    print("WallFollow Initialized")
    reactive_node = ReactiveFollowGap()
    rclpy.spin(reactive_node)

    reactive_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()