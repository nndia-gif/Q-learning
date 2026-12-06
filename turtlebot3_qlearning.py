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
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


class QLearningRobot(Node):
    def __init__(self):
        super().__init__('qlearning_robot')

        self.declare_parameter('mode', 'train')
        self.declare_parameter('episodes', 30)
        self.declare_parameter('goal_x', 1.2)
        self.declare_parameter('goal_y', 0.0)

        self.mode = self.get_parameter('mode').value
        self.max_ep = self.get_parameter('episodes').value
        self.target = (self.get_parameter('goal_x').value, self.get_parameter('goal_y').value)

        # Hyperparameter Q-Learning
        self.alpha = 0.2
        self.gamma = 0.95
        self.epsilon = 0.9 if self.mode == 'train' else 0.05

        # 3 aksi: maju, belok kiri, belok kanan
        self.aksi = [
            (0.18, 0.0),
            (0.0, 1.1),
            (0.0, -1.1),
        ]

        self.file_q = os.path.expanduser('~/q_table_tb3.json')
        self.q_table = {}
        if os.path.exists(self.file_q):
            with open(self.file_q, 'r') as f:
                self.q_table = json.load(f)

        self.pose = None
        self.titik_awal = None
        self.lidar_state = None
        self.jarak_depan = 10.0

        self.ep = 1
        self.step = 0
        self.total_reward = 0.0
        self.jarak_sebelumnya = None

        self.create_subscription(Odometry, '/odom', self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.cb_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.cb_goal, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.timer = self.create_timer(0.15, self.loop_utama)
        self.get_logger().info(f'Node Q-Learning aktif (mode={self.mode}, target={self.target})')

    def cb_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (x, y, yaw)
        if self.titik_awal is None:
            self.titik_awal = (x, y)

    def cb_scan(self, msg):
        n = len(msg.ranges)
        if n == 0:
            return

        kiri, depan, kanan = [], [], []
        for deg in range(-65, 66):
            idx = int((math.radians(deg) - msg.angle_min) / msg.angle_increment) % n
            r = msg.ranges[idx]
            if msg.range_min < r < msg.range_max:
                if deg > 20:
                    kiri.append(r)
                elif deg < -20:
                    kanan.append(r)
                else:
                    depan.append(r)

        d_kiri = min(kiri) if kiri else msg.range_max
        d_depan = min(depan) if depan else msg.range_max
        d_kanan = min(kanan) if kanan else msg.range_max
        self.jarak_depan = min(d_kiri, d_depan, d_kanan)

        s_kiri = 0 if d_kiri < 0.42 else (1 if d_kiri < 0.75 else 2)
        s_depan = 0 if d_depan < 0.42 else (1 if d_depan < 0.75 else 2)
        s_kanan = 0 if d_kanan < 0.42 else (1 if d_kanan < 0.75 else 2)
        self.lidar_state = (s_kiri, s_depan, s_kanan)

    def cb_goal(self, msg):
        if self.pose is not None:
            self.titik_awal = (self.pose[0], self.pose[1])
            self.target = (
                msg.pose.position.x - self.titik_awal[0],
                msg.pose.position.y - self.titik_awal[1],
            )
            self.jarak_sebelumnya = None
            self.get_logger().info(f'Target baru: {self.target}')

    def baca_state(self):
        rx = self.pose[0] - self.titik_awal[0]
        ry = self.pose[1] - self.titik_awal[1]
        rtheta = self.pose[2]

        sudut_goal = math.atan2(self.target[1] - ry, self.target[0] - rx)
        selisih = math.atan2(math.sin(sudut_goal - rtheta), math.cos(sudut_goal - rtheta))

        if selisih > 0.35:
            arah = 0  # kiri
        elif selisih < -0.35:
            arah = 2  # kanan
        else:
            arah = 1  # depan

        return (*self.lidar_state, arah)

    def ambil_q(self, state):
        k = str(state)
        if k not in self.q_table:
            self.q_table[k] = [0.0, 0.0, 0.0]
        return self.q_table[k]

    def pilih_aksi(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        q = self.ambil_q(state)
        return q.index(max(q))

    def kirim_kecepatan(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def reset_posisi(self):
        self.kirim_kecepatan(0.0, 0.0)
        cmd = (
         'gz service -s /world/default/set_pose '
         '--reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 500 '
         '--req \'name: "burger", position: {x: -2.0, y: -0.5, z: 0.01}, '
         'orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}\''
        )
        subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.35)
        if self.pose is not None:
            self.titik_awal = (self.pose[0], self.pose[1])

    def loop_utama(self):
        if self.pose is None or self.lidar_state is None:
            return

        if self.ep > self.max_ep:
            self.kirim_kecepatan(0.0, 0.0)
            self.get_logger().info('Selesai.', once=True)
            return

        state = self.baca_state()
        idx_aksi = self.pilih_aksi(state)
        v, w = self.aksi[idx_aksi]
        self.kirim_kecepatan(v, w)

        time.sleep(0.12)
        next_state = self.baca_state()

        rx = self.pose[0] - self.titik_awal[0]
        ry = self.pose[1] - self.titik_awal[1]
        jarak = math.hypot(self.target[0] - rx, self.target[1] - ry)
        if self.jarak_sebelumnya is None:
            self.jarak_sebelumnya = jarak

        selesai = False
        ket = ''
        if self.jarak_depan < 0.20:
            reward = -100.0
            selesai = True
            ket = 'NABRAK'
        elif jarak < 0.20:
            reward = 150.0
            selesai = True
            ket = 'SAMPAI'
        elif self.step >= 200:
            reward = -20.0
            selesai = True
            ket = 'TIMEOUT'
        else:
            reward = (self.jarak_sebelumnya - jarak) * 15.0 - 0.2

        self.jarak_sebelumnya = jarak
        self.total_reward += reward
        self.step += 1

        if self.mode == 'train':
            q = self.ambil_q(state)
            max_next = 0.0 if selesai else max(self.ambil_q(next_state))
            q[idx_aksi] += self.alpha * (reward + self.gamma * max_next - q[idx_aksi])

        if selesai:
            self.get_logger().info(
                f'Ep {self.ep}/{self.max_ep} ({ket}) | step={self.step} | reward={self.total_reward:.1f} | eps={self.epsilon:.2f}'
            )
            if self.mode == 'train':
                with open(self.file_q, 'w') as f:
                    json.dump(self.q_table, f, indent=2)
                self.epsilon = max(0.05, self.epsilon * 0.92)

            self.ep += 1
            self.step = 0
            self.total_reward = 0.0
            self.jarak_sebelumnya = None
            self.reset_posisi()


def main():
    rclpy.init()
    node = QLearningRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.kirim_kecepatan(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()