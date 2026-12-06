#!/usr/bin/env python3
import json
import math
import os
import random
import subprocess
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class TurtleBot3QLearning(Node):
    def __init__(self):
        super().__init__('turtlebot3_qlearning')

        # Parameter Q-Learning
        self.declare_parameter('mode', 'train')        # 'train' atau 'test'
        self.declare_parameter('episodes', 30)
        self.declare_parameter('alpha', 0.2)           # Learning rate
        self.declare_parameter('gamma', 0.95)          # Discount factor
        self.declare_parameter('epsilon', 0.9)         # Eksplorasi awal
        self.declare_parameter('goal_x', 1.2)          # Jarak target relatif dari posisi awal (m)
        self.declare_parameter('goal_y', 0.0)

        self.mode = self.get_parameter('mode').value
        self.max_episodes = self.get_parameter('episodes').value
        self.alpha = self.get_parameter('alpha').value
        self.gamma = self.get_parameter('gamma').value
        self.epsilon = self.get_parameter('epsilon').value if self.mode == 'train' else 0.05
        self.rel_goal = (self.get_parameter('goal_x').value, self.get_parameter('goal_y').value)

        # 3 Aksi diskrit: Maju, Belok Kiri, Belok Kanan
        self.actions = [
            (0.18, 0.0),    # Action 0: Maju lurus
            (0.08, 1.0),    # Action 1: Belok kiri
            (0.08, -1.0),   # Action 2: Belok kanan
        ]

        self.q_file = os.path.expanduser('~/q_table_turtlebot3.json')
        self.q_table = self.load_q_table()

        self.raw_pose = None
        self.ep_origin = None     # Titik awal episode agar tiap episode mulai dari (0, 0)
        self.scan_sectors = None
        self.min_front_dist = 10.0

        self.episode = 1
        self.step_count = 0
        self.total_reward = 0.0
        self.prev_dist_to_goal = None

        self.create_subscription(Odometry, '/odom', self.odom_cb, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.goal_cb, 10)

        self.pub_stamped = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.cmd_mode = None  # Dideteksi otomatis saat subscriber /cmd_vel terbaca

        self.timer = self.create_timer(0.15, self.step_loop)
        self.get_logger().info(
            f'Q-Learning siap | Mode: {self.mode.upper()} | Target relatif: {self.rel_goal}'
        )

    def load_q_table(self):
        if os.path.exists(self.q_file):
            with open(self.q_file, 'r') as f:
                return json.load(f)
        return {}

    def save_q_table(self):
        with open(self.q_file, 'w') as f:
            json.dump(self.q_table, f, indent=2)

    def get_q_values(self, state):
        key = str(state)
        if key not in self.q_table:
            self.q_table[key] = [0.0, 0.0, 0.0]
        return self.q_table[key]

    def odom_cb(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.raw_pose = (x, y, yaw)
        if self.ep_origin is None:
            self.ep_origin = (x, y)

    def scan_cb(self, msg):
        n = len(msg.ranges)
        if n == 0:
            return

        def sector_min(deg_start, deg_end):
            vals = []
            for deg in range(deg_start, deg_end + 1):
                idx = int((math.radians(deg) - msg.angle_min) / msg.angle_increment) % n
                r = msg.ranges[idx]
                if msg.range_min < r < msg.range_max:
                    vals.append(r)
            return min(vals) if vals else msg.range_max

        d_front = sector_min(-20, 20)
        d_left = sector_min(21, 65)
        d_right = sector_min(-65, -21)
        self.min_front_dist = min(d_front, d_left, d_right)

        def quantize_dist(d):
            if d < 0.35:
                return 0  # Bahaya
            elif d < 0.70:
                return 1  # Waspada
            return 2      # Aman

        self.scan_sectors = (quantize_dist(d_left), quantize_dist(d_front), quantize_dist(d_right))

    def goal_cb(self, msg):
        if self.raw_pose is not None:
            self.ep_origin = (self.raw_pose[0], self.raw_pose[1])
            self.rel_goal = (
                msg.pose.position.x - self.ep_origin[0],
                msg.pose.position.y - self.ep_origin[1],
            )
            self.prev_dist_to_goal = None
            self.get_logger().info(f'Goal baru dari RViz2: ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')

    def get_local_pose_and_goal(self):
        rx = self.raw_pose[0] - self.ep_origin[0]
        ry = self.raw_pose[1] - self.ep_origin[1]
        rtheta = self.raw_pose[2]
        return (rx, ry, rtheta), self.rel_goal

    def get_state(self):
        (rx, ry, rtheta), (gx, gy) = self.get_local_pose_and_goal()
        angle_to_goal = math.atan2(gy - ry, gx - rx)
        err_angle = math.atan2(math.sin(angle_to_goal - rtheta), math.cos(angle_to_goal - rtheta))

        if err_angle > 0.35:
            goal_dir = 0   # Goal di kiri
        elif err_angle < -0.35:
            goal_dir = 2   # Goal di kanan
        else:
            goal_dir = 1   # Goal di depan

        return (*self.scan_sectors, goal_dir)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, len(self.actions) - 1)
        q_vals = self.get_q_values(state)
        max_q = max(q_vals)
        best = [i for i, q in enumerate(q_vals) if q == max_q]
        return random.choice(best)

    def send_vel(self, v, omega):
        if self.cmd_mode is None:
            subs = self.get_subscriptions_info_by_topic('/cmd_vel')
            for s in subs:
                if 'TwistStamped' in s.topic_type:
                    self.cmd_mode = 'stamped'
                    break
                elif 'Twist' in s.topic_type:
                    self.cmd_mode = 'twist'
                    break

        if self.cmd_mode == 'twist':
            msg = Twist()
            msg.linear.x = float(v)
            msg.angular.z = float(omega)
            self.pub_twist.publish(msg)
        else:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x = float(v)
            msg.twist.angular.z = float(omega)
            self.pub_stamped.publish(msg)

    def reset_episode(self):
        self.send_vel(0.0, 0.0)
        # Kembalikan model robot di Gazebo ke posisi spawn (-2.0, -0.5)
        for model_name in ('burger', 'turtlebot3_burger'):
            req = (
                f'name: "{model_name}", '
                f'position: {{x: -2.0, y: -0.5, z: 0.01}}, '
                f'orientation: {{x: 0.0, y: 0.0, z: 0.0, w: 1.0}}'
            )
            subprocess.run(
                [
                    'gz', 'service', '-s', '/world/default/set_pose',
                    '--reqtype', 'gz.msgs.Pose',
                    '--reptype', 'gz.msgs.Boolean',
                    '--timeout', '500',
                    '--req', req,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        time.sleep(0.35)
        # Set ulang titik nol episode berdasarkan pembacaan /odom terbaru
        if self.raw_pose is not None:
            self.ep_origin = (self.raw_pose[0], self.raw_pose[1])

    def step_loop(self):
        if self.raw_pose is None or self.scan_sectors is None:
            return

        if self.episode > self.max_episodes:
            self.send_vel(0.0, 0.0)
            self.get_logger().info('Training selesai! Q-Table tersimpan di ~/q_table_turtlebot3.json', once=True)
            return

        state = self.get_state()
        action = self.choose_action(state)
        v, omega = self.actions[action]
        self.send_vel(v, omega)

        time.sleep(0.12)
        next_state = self.get_state()

        (rx, ry, _), (gx, gy) = self.get_local_pose_and_goal()
        dist_to_goal = math.hypot(gx - rx, gy - ry)
        if self.prev_dist_to_goal is None:
            self.prev_dist_to_goal = dist_to_goal

        done = False
        status = ''

        if self.min_front_dist < 0.20:
            reward = -100.0
            done = True
            status = 'TABRAKAN'
        elif dist_to_goal < 0.20:
            reward = 150.0
            done = True
            status = 'GOAL TERCAPAI'
        elif self.step_count >= 200:
            reward = -20.0
            done = True
            status = 'TIMEOUT'
        else:
            reward = (self.prev_dist_to_goal - dist_to_goal) * 15.0 - 0.2

        self.prev_dist_to_goal = dist_to_goal
        self.total_reward += reward
        self.step_count += 1

        if self.mode == 'train':
            q_vals = self.get_q_values(state)
            next_max_q = 0.0 if done else max(self.get_q_values(next_state))
            q_vals[action] += self.alpha * (reward + self.gamma * next_max_q - q_vals[action])

        if done:
            self.get_logger().info(
                f'Episode {self.episode}/{self.max_episodes} [{status}] | '
                f'Step: {self.step_count} | Reward: {self.total_reward:.1f} | '
                f'Epsilon: {self.epsilon:.2f}'
            )
            if self.mode == 'train':
                self.save_q_table()
                self.epsilon = max(0.05, self.epsilon * 0.92)

            self.episode += 1
            self.step_count = 0
            self.total_reward = 0.0
            self.prev_dist_to_goal = None
            self.reset_episode()


def main():
    rclpy.init()
    node = TurtleBot3QLearning()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send_vel(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()