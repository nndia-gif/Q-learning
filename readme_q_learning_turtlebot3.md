# Navigasi Otonom TurtleBot3 Burger Menggunakan Q-Learning (ROS 2 Jazzy)

Implementasi algoritma **Reinforcement Learning (Q-Learning)** berbasis *Q-Table* untuk navigasi penghindaran rintangan (*obstacle avoidance*) pada robot **TurtleBot3 Burger** menggunakan simulator **Gazebo** dan visualisasi **RViz2** di **Ubuntu 24.04 (ROS 2 Jazzy)**.

## Arsitektur Sistem Q-Learning

* **State Space (81 State Diskrit):**

  * Pembacaan sensor LiDAR (`/scan`) dibagi menjadi 3 sektor depan (**Kiri**, **Depan**, **Kanan**) dengan 3 level jarak: `0` (*Bahaya* $< 0{,}35\text{ m}$), `1` (*Waspada* $< 0{,}70\text{ m}$), dan `2` (*Aman*).

  * Posisi target (`/odom` terhadap `goal`) dikuantisasi menjadi 3 arah: `0` (*Kiri*), `1` (*Lurus Depan*), dan `2` (*Kanan*).

* **Action Space (3 Aksi Diskrit ke `/cmd_vel`):**

  * `Action 0`: Maju lurus ($v = 0{,}18\text{ m/s}$, $\omega = 0{,}0\text{ rad/s}$)

  * `Action 1`: Belok kiri ($v = 0{,}08\text{ m/s}$, $\omega = +1{,}0\text{ rad/s}$)

  * `Action 2`: Belok kanan ($v = 0{,}08\text{ m/s}$, $\omega = -1{,}0\text{ rad/s}$)

* **Reward Function:**

  * Mencapai target ($\text{jarak} < 0{,}20\text{ m}$): `+150.0`

  * Menabrak rintangan ($\text{jarak LiDAR} < 0{,}20\text{ m}$): `-100.0`

  * Langkah progresif: $(\Delta d \times 15{,}0) - 0{,}2$

* **Update Rule (Persamaan Bellman):**
  

  $$
  Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
  $$

## Prasyarat Sistem

* Ubuntu 24.04 LTS dengan **ROS 2 Jazzy Jalisco**

* Paket simulasi TurtleBot3 (`ros-jazzy-turtlebot3-gazebo`, `ros-jazzy-turtlebot3-description`)

* Python 3.12+

## Struktur File

```
turtlebot3_ws/
└── src/
    └── qlearning_tb3.py      # Node utama Q-Learning (Training & Testing)
~/q_table_tb3.json            # File penyimpanan nilai Q-Table hasil pembelajaran

```

## Langkah Menjalankan Simulasi

Buka **3 jendela terminal** terpisah dan jalankan tahapan berikut secara berurutan:

### 1. Menjalankan Simulasi Gazebo (Terminal 1)

Bersihkan sisa proses simulator lama (jika ada), lalu luncurkan arena simulasi standar TurtleBot3 Burger:

```
pkill -9 -f "gz|ruby|rviz2|parameter_bridge|robot_state_publisher"
source /opt/ros/jazzy/setup.bash
source ~/turtlebot3_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py

```

> **Catatan:** Pastikan simulasi pada jendela Gazebo dalam keadaan **Play** (jika ikon di pojok kiri bawah masih berbentuk segitiga `▶`, klik ikon tersebut).

### 2. Visualisasi Robot & Sensor LiDAR di RViz2 (Terminal 2)

Luncurkan RViz2 menggunakan konfigurasi bawaan model TurtleBot3:

```
source /opt/ros/jazzy/setup.bash
source ~/turtlebot3_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
rviz2 -d $(ros2 pkg prefix turtlebot3_description)/share/turtlebot3_description/rviz/model.rviz

```

Sesuaikan pengaturan tampilan pada panel RViz2:

1. **Panel Displays (Kiri)** $\rightarrow$ **Global Options:** Ubah **Fixed Frame** menjadi `odom`.

2. **Panel Views (Kanan):** Ubah **Target Frame** menjadi `base_footprint` agar kamera terpusat pada badan robot.

3. **Panel Displays (Kiri):** Hilangkan centang pada **Odometry** agar tampilan model 3D robot bersih.

4. **Tambahkan Sensor LiDAR:** Klik **Add** $\rightarrow$ tab **By topic** $\rightarrow$ pilih `/scan` (**LaserScan**), lalu atur **Style** ke `Flat Squares`, **Size (m)** ke `0.04`, dan **Reliability Policy** ke `Best Effort`.

### 3. Menjalankan Training & Testing Q-Learning (Terminal 3)

#### A. Mode Training (Pembelajaran Agen)

Hapus file *Q-Table* lama jika ingin melatih dari nol, lalu jalankan proses *training*:

```
rm -f ~/q_table_tb3.json
source /opt/ros/jazzy/setup.bash
python3 ~/turtlebot3_ws/src/turtlebot3_qlearning.py --ros-args -p mode:=train -p episodes:=30 -p goal_x:=1.2 -p goal_y:=0.0

```

Hasil pembelajaran (*Q-Table*) akan disimpan otomatis ke `~/q_table_tb3.json` setiap kali episode selesai.

#### B. Mode Testing (Pengujian Hasil Belajar)

Setelah *training* selesai, uji performa navigasi robot menggunakan *Q-Table* yang sudah terbentuk:

```
source /opt/ros/jazzy/setup.bash
for sc in lurus3 samping zigzag scurve; do
  python3 ~/turtlebot3_ws/src/turtlebot3_qlearning_v1.py --ros-args -p mode:=test -p episodes:=1 -p scenario:=$sc -p q_file:=$HOME/q_table_tb3_v7_backup.json
done


```

#### C. Melihat Isi Q-Table

Untuk menampilkan tabel nilai $Q(s, a)$ hasil pembelajaran di terminal:

```
cat ~/q_table.json

```

## Parameter Node

| Parameter | Default | Deskripsi | 
| ----- | ----- | ----- | 
| `mode` | `'train'` | Mode operasi (`'train'` untuk belajar & update Q-Table, `'test'` untuk pengujian). | 
| `episodes` | `30` | Jumlah episode percobaan yang dijalankan. | 
| `goal_x` | `1.2` | Koordinat target sumbu-X relatif terhadap titik awal episode (meter). | 
| `goal_y` | `0.0` | Koordinat target sumbu-Y relatif terhadap titik awal episode (meter). | 

## Troubleshooting

* **Robot diam di posisi awal:** Pastikan tombol **Play (`▶`)** di pojok kiri bawah jendela Gazebo sudah ditekan dan tidak ada perbedaan `ROS_DOMAIN_ID` antar terminal.

* **Mengganti titik target secara interaktif:** Klik tombol **2D Goal Pose** pada *toolbar* atas RViz2, lalu klik dan tarik arah panah di area kosong pada peta.
