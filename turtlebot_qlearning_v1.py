#!/usr/bin/env python3
import json, math, os, random, subprocess, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

SCENARIOS = {
    'lurus3': [(1.55, -0.55)],
    'samping': [(-0.55, -0.55), (-0.55, 0.55), (-0.55, 1.50)],
    'samping_kanan': [(-0.55, -0.55), (-0.55, -1.50), (0.55, -1.50)],
    'zigzag': [(-0.55, -0.55), (-0.55, 0.55), (0.55, 0.55), (1.55, 0.55)],
    'scurve': [(-0.55, -0.55), (-0.55, 0.55), (0.55, 0.55), (0.55, -0.55), (1.55, -0.55)],
    'diagonal': [(1.55, 0.55)],
}
TRAIN_POOL = [
    ((-2.0, -0.55, 0.0), (1.55, -0.55)),
    ((-0.55, -0.55, 0.0), (-0.55, 1.50)),
    ((-0.55, 0.55, 0.0), (-0.55, -1.50)),
]
# (MAJU, KIRI, KANAN sebesar 0,22 m/s, ±1.10 rad/s)
AKSI = [(0.22, 0.0), (0.04, 1.10), (0.04, -1.10)]  # maju, kiri, kanan

def to_local(wx, wy, sx, sy, syaw):
    dx, dy = wx - sx, wy - sy
    return (dx * math.cos(syaw) + dy * math.sin(syaw), -dx * math.sin(syaw) + dy * math.cos(syaw))

def mirror(state, aksi):
    ak, ad, akn, lg, ar = state
    return (akn, ad, ak, (1 - lg) if ad == 0 else 0, 2 - ar), (0 if aksi == 0 else 3 - aksi)

def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        return json.load(f)

def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

class QLearningTB3(Node):
    def __init__(self):
        super().__init__('qlearning_robot_v7')
        for k, v in [('mode', 'train'), ('episodes', 60), ('scenario', 'zigzag'), ('q_file', ''), ('use_mirror', True)]:
            self.declare_parameter(k, v)
        self.mode = self.get_parameter('mode').value
        self.max_ep = self.get_parameter('episodes').value
        self.scenario = self.get_parameter('scenario').value
        self.use_mirror = self.get_parameter('use_mirror').value
        q_ov = self.get_parameter('q_file').value

        self.is_train = (self.mode == 'train')
        # eps/eksplorasi sebesar 0,5 (train)/ 0.0 (test), turun ke 0.05
        self.eps = 0.50 if self.is_train else 0.0 
        # alpha (kecepatan belajar) sebesar 0.25 (train) / 0.0 (test)
        self.alpha = 0.25 if self.is_train else 0.0
        # gamma = 0.85, batas sensor state: samping 0.34 m, depan 0.45 m
        self.gamma, self.t_side, self.t_front = 0.85, 0.34, 0.45

        self.f_q = os.path.expanduser('~/q_table_tb3_v7.json')
        self.f_best = os.path.expanduser('~/q_table_tb3_v7_best.json')
        load_f = os.path.expanduser(q_ov) if q_ov else (self.f_best if not self.is_train and os.path.exists(self.f_best) else self.f_q)
        self.q = load_json(load_f)

        self.hist, self.best_sc, self.best_sr, self.has_win6 = [], -1e9, -1e9, False
        self.pose = self.origin = self.lidar = self.prev = self.settle_pose = None
        self.dk = self.dd = self.dkn = self.dmin = self.dmin_360 = self.wp_min360 = 10.0
        self.ang_360 = self.wp_ang360 = 0
        self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
        # batas langkh (timeout)=200 (train) / 500 (test)
        self.ep, self.step, self.rew, self.max_step = 1, 0, 0.0, (200 if self.is_train else 500)
        self.rem_ticks, self.tunggu, self.scan_n, self.odom_n, self.t_reset = 2, False, 0, 0, 0.0
        self.done, self.rviz_ov = False, False
        self.set_misi(1)

        self.create_subscription(Odometry, '/odom', self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.cb_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.cb_goal, 10)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        # tick (detak kontrol) = 0.18 detik sekali
        self.create_timer(0.18, self.loop)
        self.get_logger().info(f'Aktif | mode={self.mode} | scenario={self.scenario} | file={os.path.basename(load_f)} | states={len(self.q)} | wp={len(self.wps)}')

    def set_misi(self, ep_num):
        if self.is_train:
            self.spawn, goal = TRAIN_POOL[(ep_num - 1) % len(TRAIN_POOL)]
            self.wps = [to_local(*goal, *self.spawn)]
        else:
        # reset pose awal (-2.0, -0.55, 0.0) & rem_ticks = 2
            self.spawn = (-2.0, -0.55, 0.0)
            self.wps = [to_local(*g, *self.spawn) for g in SCENARIOS.get(self.scenario, SCENARIOS['lurus3'])]
        self.wi, self.target, self.rviz_ov = 0, self.wps[0], False
        self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
        self.wp_min360, self.wp_ang360 = 10.0, 0

    def cb_odom(self, msg):
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        self.pose = (p.x, p.y, yaw)
        if self.origin is None:
            self.origin = self.pose
        if self.tunggu:
            self.odom_n += 1

    def cb_scan(self, msg):
        if self.rem_ticks > 0 or not msg.ranges:
            return
        n = len(msg.ranges)
        kiri, depan, kanan = [], [], []
        # sektor LiDAR -75 sd +75 (blind spot -20...+20)
        for deg in range(-75, 76):
            r = msg.ranges[int((math.radians(deg) - msg.angle_min) / msg.angle_increment) % n]
            if msg.range_min < r < msg.range_max:
                (kiri if deg > 20 else (kanan if deg < -20 else depan)).append(r)
        self.dk = min(kiri) if kiri else msg.range_max
        self.dd = min(depan) if depan else msg.range_max
        self.dkn = min(kanan) if kanan else msg.range_max
        self.dmin = min(self.dk, self.dd, self.dkn)
        self.dmin_360, self.ang_360 = msg.range_max, 0
        for i, r in enumerate(msg.ranges):
            if msg.range_min < r < msg.range_max and r < self.dmin_360:
                ang = msg.angle_min + i * msg.angle_increment
                self.dmin_360 = r
                self.ang_360 = int(round(math.degrees(math.atan2(math.sin(ang), math.cos(ang)))))
        if not self.tunggu and self.dmin_360 < self.wp_min360:
            self.wp_min360, self.wp_ang360 = self.dmin_360, self.ang_360
        ad = int(self.dd >= self.t_front)
        self.lidar = (int(self.dk >= self.t_side), ad, int(self.dkn >= self.t_side), (0 if self.dk >= self.dkn else 1) if ad == 0 else 0)
        if self.tunggu:
            self.scan_n += 1

    def cb_goal(self, msg):
        if self.pose:
            self.origin = self.pose
            self.wps = [to_local(msg.pose.position.x, msg.pose.position.y, *self.origin)]
            self.wi, self.target, self.rviz_ov, self.prev = 0, self.wps[0], True, None
            self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
            self.wp_min360, self.wp_ang360 = 10.0, 0
            self.get_logger().info(f'Goal RViz2 (lokal): ({self.target[0]:.2f}, {self.target[1]:.2f})')

    def local_pose(self):
        rx, ry = to_local(self.pose[0], self.pose[1], *self.origin)
        return rx, ry, math.atan2(math.sin(self.pose[2] - self.origin[2]), math.cos(self.pose[2] - self.origin[2]))

    def get_state(self):
        rx, ry, rt = self.local_pose()
        goal_ang = math.atan2(self.target[1] - ry, self.target[0] - rx)
        diff = math.atan2(math.sin(goal_ang - rt), math.cos(goal_ang - rt))
        # batas arah target (ar) = ±0.25 rad (sekitar 14°)
        arah = 0 if diff > 0.25 else (2 if diff < -0.25 else 1)
        return (*self.lidar, arah), abs(diff), diff

    def qrow(self, s):
        return self.q.setdefault(str(s), [0.0, 0.0, 0.0])

    def cmd(self, v, w):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_link'
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.pub.publish(m)

    def teleport(self):
        sx, sy, syaw = self.spawn
        cmd = (f'gz service -s /world/default/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean '
               f'--timeout 1500 --req \'name: "burger", position: {{x: {sx:.3f}, y: {sy:.3f}, z: 0.01}}, '
               f'orientation: {{x: 0.0, y: 0.0, z: {math.sin(syaw/2):.5f}, w: {math.cos(syaw/2):.5f}}}\'')
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if res.returncode != 0 or 'false' in res.stdout.lower():
            self.get_logger().warning(f'Reset pose gagal: {res.stdout.strip()}')
        self.lidar, self.dmin, self.dmin_360, self.ang_360 = None, 10.0, 10.0, 0
        self.wp_min360, self.wp_ang360 = 10.0, 0
        self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
        self.step, self.rew, self.prev = 0, 0.0, None
        self.scan_n = self.odom_n = 0
        self.settle_pose, self.t_reset, self.tunggu = None, time.monotonic(), True

    def finish_check(self, menang):
        save_json(self.f_q, self.q)
        self.hist.append((menang, self.rew))
        if menang:
            simpan = False
            if len(self.hist) >= 6:
                l6 = self.hist[-6:]
                w6 = sum(w for w, _ in l6)
                sc = w6 * 100.0 + sum(r for _, r in l6) / 6.0
                if w6 >= 4 and sc > self.best_sc:
                    self.best_sc, self.has_win6, simpan = sc, True, True
            if not self.has_win6 and self.rew > self.best_sr:
                self.best_sr, simpan = self.rew, True
            if simpan:
                save_json(self.f_best, self.q)
                self.get_logger().info(f'  -> Snapshot terbaik disimpan ke {os.path.basename(self.f_best)}')
        # turun ke 0.05 dari mode train sebesar 0.5 dan mode train 0.0
        self.eps = max(0.05, self.eps * 0.95)
        # menjadi 0.08 kecepatan belajar
        self.alpha = max(0.08, self.alpha * 0.985)

    def print_summary(self):
        label, path = ['MAJU', 'KIRI', 'KANAN'], (self.f_best if os.path.exists(self.f_best) else self.f_q)
        qt = load_json(path)
        if not qt:
            return
        self.get_logger().info(f'--- Ringkasan ({os.path.basename(path)}, {len(qt)} state) ---')
        for s in [(1,1,1,0,0), (1,1,1,0,1), (1,1,1,0,2), (1,0,1,0,1), (1,0,1,1,1)]:
            if str(s) in qt:
                qv = qt[str(s)]
                self.get_logger().info(f'  {s} -> {[round(v, 1) for v in qv]} => {label[qv.index(max(qv))]}')

    def loop(self):
        if self.pose is None or self.done:
            return
        if self.rem_ticks > 0:
            self.cmd(0.0, 0.0)
            self.rem_ticks -= 1
            if self.rem_ticks == 0:
                self.teleport()
            return
        if self.tunggu:
            self.cmd(0.0, 0.0)
            dt = time.monotonic() - self.t_reset
            diam = (self.settle_pose is not None and math.hypot(self.pose[0] - self.settle_pose[0], self.pose[1] - self.settle_pose[1]) < 0.01
                    and abs(math.atan2(math.sin(self.pose[2] - self.settle_pose[2]), math.cos(self.pose[2] - self.settle_pose[2]))) < 0.02)
            self.settle_pose = self.pose
            if (dt >= 1.0 and self.scan_n >= 3 and self.odom_n >= 3 and diam) or dt >= 2.5:
                self.origin, self.tunggu = self.pose, False
            return
        if self.lidar is None:
            return
        if self.ep > self.max_ep and not self.rviz_ov:
            self.cmd(0.0, 0.0)
            if self.is_train:
                self.print_summary()
            self.get_logger().info('Selesai.')
            self.done = True
            return

        state, ang_err, diff = self.get_state()
        rx, ry, ryaw = self.local_pose()
        jarak = math.hypot(self.target[0] - rx, self.target[1] - ry)

        if self.prev is not None:
            ps, pa, pj, pjmin, pang, pdiff, pdd, pdk, pdkn = self.prev
            selesai, menang, ket = False, 0, ''
            # reward (sampai = +120, nabrak = -60, timeout = -40)
            if self.dmin < 0.20:
                r, selesai, ket = -60.0, True, f'NABRAK (WP {self.wi+1}/{len(self.wps)})'
            elif jarak < (0.18 if self.wi + 1 < len(self.wps) else 0.28):
                if self.wi + 1 < len(self.wps):
                    self.wi += 1
                    self.target, self.prev = self.wps[self.wi], None
                    self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
                    self.get_logger().info(
                        f'  -> WP {self.wi}/{len(self.wps)} tercapai! '
                        f'pos=({rx:.2f},{ry:.2f}) d={jarak:.2f} '
                        f'min360={self.wp_min360:.2f}@{self.wp_ang360} | '
                        f'Lanjut ({self.target[0]:.2f}, {self.target[1]:.2f})'
                    )
                    self.wp_min360, self.wp_ang360 = 10.0, 0
                    return
                r, selesai, menang, ket = 120.0, True, 1, 'SAMPAI'
            # timeout = -40
            elif self.step >= self.max_step:
                r, selesai, ket = -40.0, True, f'TIMEOUT (WP {self.wi+1}/{len(self.wps)} pos=({rx:.2f},{ry:.2f}) yaw={math.degrees(ryaw):.0f} d=({self.dk:.2f},{self.dd:.2f},{self.dkn:.2f}) d360={self.dmin_360:.2f}@{self.ang_360} st={state})'
            # reward per langkah : +50 x Δjarak - 0.25
            # depan tertutup -4/+3/-1, heading ×6.0 (penalti -1.0), dekat halangan < 0.35 (±1.5)
            else:
                r = (pj - jarak) * 50.0 - 0.25
                if pdd < self.t_front:
                    r += -4.0 if pa == 0 else (3.0 if (pa == 1) == (pdk >= pdkn) else -1.0)
                else:
                    r += (pang - ang_err) * 6.0
                    if (abs(pdiff) <= 0.25 and pa != 0) or (pdiff > 0.25 and pa == 2) or (pdiff < -0.25 and pa == 1):
                        r -= 1.0
                if self.dmin < 0.35:
                    r += 1.5 if self.dmin > pjmin else -1.5

            self.rew += r
            if self.is_train and not self.rviz_ov:
                q = self.qrow(ps)
                q[pa] += self.alpha * (r + self.gamma * (0.0 if selesai else max(self.qrow(state))) - q[pa])
                if self.use_mirror:
                    ms, ma = mirror(ps, pa)
                    mns, _ = mirror(state, 0)
                    mq = self.qrow(ms)
                    mq[ma] += self.alpha * (r + self.gamma * (0.0 if selesai else max(self.qrow(mns))) - mq[ma])

            if selesai:
                self.get_logger().info(
                    f'Ep {self.ep}/{self.max_ep} ({ket}) | pos=({rx:.2f},{ry:.2f}) | '
                    f'step={self.step} | reward={self.rew:.1f} | '
                    f'min360={self.wp_min360:.2f}@{self.wp_ang360} | '
                    f'eps={self.eps:.2f} | alpha={self.alpha:.2f}'
                )
                if self.rviz_ov:
                    self.cmd(0.0, 0.0)
                    self.rviz_ov, self.prev = False, None
                    self.best_d, self.stuck_n, self.esc_n, self.esc_a = 1e9, 0, 0, 0
                    self.wp_min360, self.wp_ang360 = 10.0, 0
                    return
                if self.is_train:
                    self.finish_check(menang)
                self.ep += 1
                if self.ep <= self.max_ep:
                    self.set_misi(self.ep)
                    self.cmd(0.0, 0.0)
                    self.rem_ticks = 2
                return

        if not self.is_train and self.esc_n == 0:
            if jarak < self.best_d - 0.05:
                self.best_d, self.stuck_n = jarak, 0
            else:
                self.stuck_n += 1

        ak, ad, akn, lg, ar = state
        # safety shield samping < 0.3 m, depan < 0.36 m
        if self.dk < 0.30 or self.dkn < 0.30 or self.dd < 0.36:
            self.esc_n = 0
            a = 1 if self.dk >= self.dkn else 2
        elif not self.is_train and self.esc_n > 0:
            a = self.esc_a
            self.esc_n -= 1
        # stagnan < 0.05 m selama 20 tick, maju 7+1 tick. jika depan >= 0.5 m (selain itu belok 3+1 tick)
        elif not self.is_train and self.stuck_n >= 20:
            self.stuck_n = 0
            if self.dd >= 0.50:
                self.esc_a, self.esc_n = 0, 7  # ~0.32 m maju (+1 tick sekarang)
            else:
                self.esc_a, self.esc_n = (1 if self.dk >= self.dkn else 2), 3
            a = self.esc_a
            self.get_logger().info(
                f'  [ESC] WP {self.wi+1}/{len(self.wps)} pos=({rx:.2f},{ry:.2f}) '
                f'yaw={math.degrees(ryaw):.0f} d=({self.dk:.2f},{self.dd:.2f},{self.dkn:.2f}) '
                f'd360={self.dmin_360:.2f}@{self.ang_360} -> {["MAJU","KIRI","KANAN"][a]}'
            )
        else:
            valid = [i for i in (0, 1, 2) if (i != 0 or ad) and (i != 1 or ak) and (i != 2 or akn)]
            if not valid:
                valid = [2 if lg else 1] if not ad else [0]
            if random.random() < self.eps:
                a = random.choice(valid)
            else:
                qv = self.qrow(state)
                mx = max(qv[i] for i in valid)
                best = [i for i in valid if qv[i] == mx]
                a = random.choice(best) if self.is_train else best[0]
                if not self.is_train and ad:
                    if (not ak and ar == 0) or (not akn and ar == 2):
                        a = 0
                    elif self.prev is not None and self.prev[1] in (1, 2) and a == 3 - self.prev[1]:
                        a = 0
        self.cmd(*AKSI[a])
        self.prev = (state, a, jarak, self.dmin, ang_err, diff, self.dd, self.dk, self.dkn)
        self.step += 1

def main():
    rclpy.init()
    node = QLearningTB3()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd(0.0, 0.0)
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
