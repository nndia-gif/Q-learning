#!/usr/bin/env python3
import json
import math
import os
import random
import subprocess
import time#!/usr/bin/env python3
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
        self.declare_parameter('episodes', 60)
        self.declare_parameter('goal_x', 2.55)
        self.declare_parameter('goal_y', 0.0)
        self.declare_parameter('use_best', True)

        self.mode = self.get_parameter('mode').value
        self.max_ep = self.get_parameter('episodes').value
        self.target = (self.get_parameter('goal_x').value, self.get_parameter('goal_y').value)
        self.use_best = self.get_parameter('use_best').value

        # Hyperparameter Q-Learning (alpha & epsilon ikut meluruh agar Q tidak mudah rusak)
        self.alpha = 0.20 if self.mode == 'train' else 0.0
        self.alpha_min = 0.05
        self.gamma = 0.95
        self.epsilon = 0.65 if self.mode == 'train' else 0.0

        # 3 aksi halus untuk TurtleBot3 Burger: maju, belok kiri, belok kanan
        self.aksi = [
            (0.22, 0.0),
            (0.05, 1.30),
            (0.05, -1.30),
        ]

        self.file_q = os.path.expanduser('~/q_table_tb3.json')
        self.file_q_best = os.path.expanduser('~/q_table_tb3_best.json')

        # Saat testing, utamakan snapshot terbaik jika tersedia
        file_muat = self.file_q
        if self.mode == 'test' and self.use_best and os.path.exists(self.file_q_best):
            file_muat = self.file_q_best

        self.q_table = {}
        if os.path.exists(file_muat):
            with open(file_muat, 'r') as f:
                self.q_table = json.load(f)

        self.histori_ep = []
        self.best_avg_reward = -1e9
        self.best_single_reward = -1e9
        self.ada_best_window = False

        self.pose = None
        self.titik_awal = None
        self.lidar_state = None
        self.d_kiri = 10.0
        self.d_depan = 10.0
        self.d_kanan = 10.0
        self.jarak_min = 10.0

        self.ep = 1
        self.step = 0
        self.total_reward = 0.0

        self.prev_state = None
        self.prev_aksi = None
        self.prev_jarak = None
        self.prev_jarak_min = None
        self.prev_ang_err = None
        self.prev_d_depan = 10.0
        self.prev_d_kiri = 10.0
        self.prev_d_kanan = 10.0

        self.sedang_reset = False
        self.tunggu_scan = False
        self.scan_baru = 0
        self.waktu_reset_selesai = 0.0

        self.create_subscription(Odometry, '/odom', self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.cb_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.cb_goal, 10)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.timer = self.create_timer(0.18, self.loop_utama)
        self.get_logger().info(
            f'Q-Learning V5 aktif | mode={self.mode} | file={os.path.basename(file_muat)} | '
            f'target={self.target} | states={len(self.q_table)}'
        )

    def cb_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (x, y, yaw)
        if self.titik_awal is None:
            self.titik_awal = (x, y, yaw)

    def cb_scan(self, msg):
        if self.sedang_reset:
            return
        n = len(msg.ranges)
        if n == 0:
            return

        kiri, depan, kanan = [], [], []
        for deg in range(-80, 81):
            idx = int((math.radians(deg) - msg.angle_min) / msg.angle_increment) % n
            r = msg.ranges[idx]
            if msg.range_min < r < msg.range_max:
                if deg > 20:
                    kiri.append(r)
                elif deg < -20:
                    kanan.append(r)
                else:
                    depan.append(r)

        self.d_kiri = min(kiri) if kiri else msg.range_max
        self.d_depan = min(depan) if depan else msg.range_max
        self.d_kanan = min(kanan) if kanan else msg.range_max
        self.jarak_min = min(self.d_kiri, self.d_depan, self.d_kanan)

        # 48 state konsisten dengan reward: (aman_kiri, aman_depan, aman_kanan, sisi_lebih_lega, arah_goal)
        aman_kiri = 1 if self.d_kiri >= 0.42 else 0
        aman_depan = 1 if self.d_depan >= 0.42 else 0
        aman_kanan = 1 if self.d_kanan >= 0.42 else 0
        sisi_lega = 0 if self.d_kiri >= self.d_kanan else 1  # 0=kiri lebih lega, 1=kanan lebih lega
        self.lidar_state = (aman_kiri, aman_depan, aman_kanan, sisi_lega)

        if self.tunggu_scan:
            self.scan_baru += 1

    def cb_goal(self, msg):
        if self.pose is not None:
            self.titik_awal = (self.pose[0], self.pose[1], self.pose[2])
            dx = msg.pose.position.x - self.titik_awal[0]
            dy = msg.pose.position.y - self.titik_awal[1]
            yaw0 = self.titik_awal[2]
            self.target = (
                dx * math.cos(yaw0) + dy * math.sin(yaw0),
                -dx * math.sin(yaw0) + dy * math.cos(yaw0),
            )
            self.reset_memori_step()
            self.get_logger().info(f'Target baru dari RViz2: {self.target}')

    def posisi_lokal(self):
        dx = self.pose[0] - self.titik_awal[0]
        dy = self.pose[1] - self.titik_awal[1]
        yaw0 = self.titik_awal[2]
        rx = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        ry = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        rtheta = math.atan2(math.sin(self.pose[2] - yaw0), math.cos(self.pose[2] - yaw0))
        return rx, ry, rtheta

    def baca_state(self):
        rx, ry, rtheta = self.posisi_lokal()
        sudut_goal = math.atan2(self.target[1] - ry, self.target[0] - rx)
        selisih = math.atan2(math.sin(sudut_goal - rtheta), math.cos(sudut_goal - rtheta))
        if selisih > 0.25:
            arah = 0  # target di kiri
        elif selisih < -0.25:
            arah = 2  # target di kanan
        else:
            arah = 1  # target di depan
        return (*self.lidar_state, arah), abs(selisih)

    def ambil_q(self, state):
        k = str(state)
        if k not in self.q_table:
            self.q_table[k] = [0.0, 0.0, 0.0]
        return self.q_table[k]

    def pilih_aksi(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        q = self.ambil_q(state)
        if self.mode == 'train':
            max_q = max(q)
            terbaik = [i for i, val in enumerate(q) if val == max_q]
            return random.choice(terbaik)
        return q.index(max(q))

    def kirim_kecepatan(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(w)
        self.cmd_pub.publish(msg)

    def reset_memori_step(self):
        self.prev_state = None
        self.prev_aksi = None
        self.prev_jarak = None
        self.prev_jarak_min = None
        self.prev_ang_err = None

    def simpan_json(self, path):
        with open(path, 'w') as f:
            json.dump(self.q_table, f, indent=2)

    def reset_posisi(self):
        self.sedang_reset = True
        self.kirim_kecepatan(0.0, 0.0)
        cmd = (
            'gz service -s /world/default/set_pose '
            '--reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 1500 '
            '--req \'name: "burger", position: {x: -2.0, y: -0.5, z: 0.01}, '
            'orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}\''
        )
        hasil = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if hasil.returncode != 0 or 'false' in hasil.stdout.lower():
            self.get_logger().warning(
                f'Reset pose Gazebo mungkin gagal! rc={hasil.returncode} out={hasil.stdout.strip()}'
            )

        self.lidar_state = None
        self.jarak_min = 10.0
        self.step = 0
        self.total_reward = 0.0
        self.reset_memori_step()

        self.scan_baru = 0
        self.waktu_reset_selesai = time.monotonic()
        self.tunggu_scan = True
        self.sedang_reset = False

    def loop_utama(self):
        if self.sedang_reset or self.pose is None:
            return

        if self.tunggu_scan:
            self.kirim_kecepatan(0.0, 0.0)
            if (time.monotonic() - self.waktu_reset_selesai) >= 0.6 and self.scan_baru >= 2:
                self.titik_awal = (self.pose[0], self.pose[1], self.pose[2])
                self.tunggu_scan = False
            return

        if self.lidar_state is None:
            return

        if self.ep > self.max_ep:
            self.kirim_kecepatan(0.0, 0.0)
            self.get_logger().info('Training/Testing V5 selesai.', once=True)
            return

        state, ang_err = self.baca_state()
        rx, ry, _ = self.posisi_lokal()
        jarak = math.hypot(self.target[0] - rx, self.target[1] - ry)

        if self.prev_state is not None:
            selesai = False
            ket = ''
            menang = 0
            if self.jarak_min < 0.20:
                reward = -100.0
                selesai = True
                ket = 'NABRAK'
            elif jarak < 0.25:
                reward = 200.0
                selesai = True
                menang = 1
                ket = 'SAMPAI'
            elif self.step >= 300:
                reward = -30.0
                selesai = True
                ket = 'TIMEOUT'
            else:
                reward = (self.prev_jarak - jarak) * 30.0 - 0.1
                if self.prev_d_depan < 0.45:
                    # Konsisten dengan fitur sisi_lega di state (0=kiri >= kanan)
                    kiri_lebih_lega = self.prev_d_kiri >= self.prev_d_kanan
                    if self.prev_aksi == 0:
                        reward -= 3.0
                    elif (self.prev_aksi == 1 and kiri_lebih_lega) or (
                        self.prev_aksi == 2 and not kiri_lebih_lega
                    ):
                        reward += 2.0
                    else:
                        reward -= 1.0
                elif self.jarak_min < 0.40:
                    reward += 1.5 if self.jarak_min > self.prev_jarak_min else -1.5
                else:
                    reward += (self.prev_ang_err - ang_err) * 2.0

            self.total_reward += reward
            if self.mode == 'train':
                q = self.ambil_q(self.prev_state)
                max_next = 0.0 if selesai else max(self.ambil_q(state))
                q[self.prev_aksi] += self.alpha * (
                    reward + self.gamma * max_next - q[self.prev_aksi]
                )

            if selesai:
                self.get_logger().info(
                    f'Ep {self.ep}/{self.max_ep} ({ket}) | step={self.step} | '
                    f'reward={self.total_reward:.1f} | eps={self.epsilon:.2f} | alpha={self.alpha:.2f}'
                )
                if self.mode == 'train':
                    self.simpan_json(self.file_q)
                    self.histori_ep.append((menang, self.total_reward))

                    # Simpan snapshot terbaik: utamakan rata-rata 5 episode (>=2x SAMPAI)
                    simpan_best = False
                    if len(self.histori_ep) >= 5:
                        last5 = self.histori_ep[-5:]
                        win5 = sum(w for w, _ in last5)
                        avg5 = sum(r for _, r in last5) / 5.0
                        if win5 >= 2 and avg5 > self.best_avg_reward:
                            self.best_avg_reward = avg5
                            self.ada_best_window = True
                            simpan_best = True
                    if not self.ada_best_window and menang == 1 and self.total_reward > self.best_single_reward:
                        self.best_single_reward = self.total_reward
                        simpan_best = True
                    if simpan_best:
                        self.simpan_json(self.file_q_best)
                        self.get_logger().info(
                            f'  -> Snapshot terbaik disimpan ke {os.path.basename(self.file_q_best)}'
                        )

                    self.epsilon = max(0.05, self.epsilon * 0.90)
                    self.alpha = max(self.alpha_min, self.alpha * 0.95)

                self.ep += 1
                self.reset_posisi()
                return

        self.prev_jarak = jarak
        self.prev_jarak_min = self.jarak_min
        self.prev_ang_err = ang_err
        self.prev_d_depan = self.d_depan
        self.prev_d_kiri = self.d_kiri
        self.prev_d_kanan = self.d_kanan

        idx_aksi = self.pilih_aksi(state)
        v, w = self.aksi[idx_aksi]
        self.kirim_kecepatan(v, w)

        self.prev_state = state
        self.prev_aksi = idx_aksi
        self.step += 1


def main():
    rclpy.init()
    node = QLearningRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.kirim_kecepatan(0.0, 0.0)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()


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
