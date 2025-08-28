# fusion_estimator_node.py

import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

# ==============================================================================
# 滤波器类、模型和噪声定义 (这部分保持不变)
# ==============================================================================
from scipy.linalg import cholesky
L = 4 
Q = np.diag([0.1, 0.1, 0.2, 0.1])**2 
M1 = 3
R1 = np.diag([1.0, 1.0, 0.5])**2
M2 = 3
R2 = np.diag([0.5, 0.05, 0.2])**2

def f(x, dt):
    x_pos, y_pos, v, theta = x
    w = 0.5
    v_next = v
    theta_next = (theta + w * dt) % (2 * np.pi)
    if abs(w) < 1e-6:
        x_next = x_pos + v * np.cos(theta) * dt
        y_next = y_pos + v * np.sin(theta) * dt
    else:
        radius = v / w
        x_next = x_pos + radius * (np.sin(theta_next) - np.sin(theta))
        y_next = y_pos - radius * (np.cos(theta_next) - np.cos(theta))
    return np.array([x_next, y_next, v_next, theta_next])

def h1(x):
    x_pos, y_pos, v, theta = x
    return np.array([x_pos, y_pos, v])

def h2(x):
    x_pos, y_pos, v, theta = x
    r = np.sqrt(x_pos**2 + y_pos**2)
    phi = np.arctan2(y_pos, x_pos)
    return np.array([r, phi, v])

# EKF 和 UKF 类的代码保持不变，这里为了完整性全部粘贴
class ExtendedKalmanFilter:
    def __init__(self, x0, P0):
        self.x = np.copy(x0)
        self.P = np.copy(P0)

    def predict(self, dt):
        x_pos, y_pos, v, theta = self.x
        w = 0.5
        F = np.eye(L)
        if abs(w) < 1e-6:
            F[0, 2] = np.cos(theta) * dt
            F[0, 3] = -v * np.sin(theta) * dt
            F[1, 2] = np.sin(theta) * dt
            F[1, 3] = v * np.cos(theta) * dt
        else:
            F[0, 2] = (np.sin(theta + w * dt) - np.sin(theta)) / w
            F[0, 3] = (v / w) * (np.cos(theta + w * dt) - np.cos(theta))
            F[1, 2] = (-np.cos(theta + w * dt) + np.cos(theta)) / w
            F[1, 3] = (v / w) * (np.sin(theta + w * dt) - np.sin(theta))
        F[3, 3] = 1
        self.x = f(self.x, dt)
        self.P = F @ self.P @ F.T + Q

    def update_s1(self, z):
        H1 = np.zeros((M1, L))
        H1[0, 0] = 1; H1[1, 1] = 1; H1[2, 2] = 1
        z_pred = h1(self.x)
        y = z - z_pred
        S = H1 @ self.P @ H1.T + R1
        K = self.P @ H1.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(L) - K @ H1) @ self.P

    def update_s2(self, z):
        x, y, v, theta = self.x
        r = np.sqrt(x**2 + y**2); r = 1e-6 if r < 1e-6 else r
        H2 = np.zeros((M2, L))
        H2[0, 0] = x / r; H2[0, 1] = y / r
        H2[1, 0] = -y / (r**2); H2[1, 1] = x / (r**2)
        H2[2, 2] = 1
        z_pred = h2(self.x)
        y = z - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
        S = H2 @ self.P @ H2.T + R2
        K = self.P @ H2.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(L) - K @ H2) @ self.P

class UnscentedKalmanFilter:
    def __init__(self, x0, P0, alpha, beta, kappa):
        self.x = np.copy(x0)
        self.P = np.copy(P0)
        self.alpha = alpha; self.beta = beta; self.kappa = kappa
        self.lambda_ = self.alpha**2 * (L + self.kappa) - L
        self.wm = np.full(2*L+1, 0.5/(L+self.lambda_)); self.wc = np.full(2*L+1, 0.5/(L+self.lambda_))
        self.wm[0] = self.lambda_/(L+self.lambda_); self.wc[0] = self.lambda_/(L+self.lambda_)+(1-self.alpha**2+self.beta)

    def predict(self, dt):
        sigma_points = self._generate_sigma_points()
        self.predicted_sigma_points = np.array([f(sp, dt) for sp in sigma_points.T]).T
        self.x = self.predicted_sigma_points @ self.wm
        P_pred = np.zeros((L, L))
        for i in range(2*L+1):
            diff = self.predicted_sigma_points[:, i] - self.x
            diff[3] = (diff[3] + np.pi) % (2 * np.pi) - np.pi
            P_pred += self.wc[i] * np.outer(diff, diff)
        self.P = P_pred + Q

    def update_s1(self, z):
        measurement_sigma_points = np.array([h1(sp) for sp in self.predicted_sigma_points.T]).T
        z_pred = measurement_sigma_points @ self.wm
        S = np.zeros((M1, M1)); T = np.zeros((L, M1))
        for i in range(2*L+1):
            z_diff = measurement_sigma_points[:, i] - z_pred
            S += self.wc[i] * np.outer(z_diff, z_diff)
            x_diff = self.predicted_sigma_points[:, i] - self.x
            x_diff[3] = (x_diff[3] + np.pi) % (2 * np.pi) - np.pi
            T += self.wc[i] * np.outer(x_diff, z_diff)
        S += R1; K = T @ np.linalg.inv(S)
        y = z - z_pred
        self.x = self.x + K @ y; self.P = self.P - K @ S @ K.T

    def update_s2(self, z):
        measurement_sigma_points = np.array([h2(sp) for sp in self.predicted_sigma_points.T]).T
        z_pred = measurement_sigma_points @ self.wm
        S = np.zeros((M2, M2)); T = np.zeros((L, M2))
        for i in range(2*L+1):
            z_diff = measurement_sigma_points[:, i] - z_pred
            z_diff[1] = (z_diff[1] + np.pi) % (2 * np.pi) - np.pi
            S += self.wc[i] * np.outer(z_diff, z_diff)
            x_diff = self.predicted_sigma_points[:, i] - self.x
            x_diff[3] = (x_diff[3] + np.pi) % (2 * np.pi) - np.pi
            T += self.wc[i] * np.outer(x_diff, z_diff)
        S += R2; K = T @ np.linalg.inv(S)
        y = z - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi
        self.x = self.x + K @ y; self.P = self.P - K @ S @ K.T

    def _generate_sigma_points(self):
        try:
            sqrt_P = cholesky((L + self.lambda_) * self.P, lower=True)
        except np.linalg.LinAlgError:
            return np.tile(self.x[:, np.newaxis], (1, 2 * L + 1))
        sigma_points = np.zeros((L, 2 * L + 1)); sigma_points[:, 0] = self.x
        for i in range(L):
            sigma_points[:, i + 1] = self.x + sqrt_P[:, i]
            sigma_points[:, i + L + 1] = self.x - sqrt_P[:, i]
        return sigma_points

class FusionEstimatorNode(Node):
    def __init__(self):
        super().__init__('fusion_estimator_node2')
        
        # --- 初始化状态和滤波器 ---
        x0 = np.array([1.0, -1.0, 4.5, np.pi / 2.2]) 
        P0 = np.diag([2.0, 2.0, 1.0, 0.5])**2
        
        self.ekf = ExtendedKalmanFilter(x0, P0)
        self.ukf = UnscentedKalmanFilter(x0, P0, alpha=1e-3, beta=2, kappa=0)

        # --- 初始化时间戳 ---
        self.last_update_time = None # MODIFIED: 初始设为None，在第一次收到S2消息时初始化
        
        # --- NEW: 新增变量用于缓存低频传感器数据 ---
        self.last_z1 = None # 用于存储传感器1的最新测量值
        self.new_s1_data_available = False # 标志位，为True表示有新的S1数据

        # --- 创建Subscriber ---
        self.create_subscription(Float64MultiArray, '/sensor1', self.sensor1_callback, 10)
        self.create_subscription(Float64MultiArray, '/sensor2', self.sensor2_callback, 10)
        
        # --- 创建Publisher ---
        self.ekf_path_pub = self.create_publisher(Path, '/ekf_path', 10)
        self.ukf_path_pub = self.create_publisher(Path, '/ukf_path', 10)
        self.ekf_path_msg = Path()
        self.ukf_path_msg = Path()
        self.ekf_path_msg.header.frame_id = "map"
        self.ukf_path_msg.header.frame_id = "map"

        self.get_logger().info('Fusion estimator node started. Waiting for sensor data...')
        
    # MODIFIED: sensor1_callback现在只缓存数据，不触发融合
    def sensor1_callback(self, msg):
        """处理来自/sensor1的数据：仅缓存最新数据并设置标志位"""
        self.get_logger().info('Received and cached fresh S1 data.')
        self.last_z1 = np.array(msg.data)
        self.new_s1_data_available = True
        
    # MODIFIED: sensor2_callback成为驱动整个融合过程的核心
    def sensor2_callback(self, msg):
        """
        处理来自/sensor2的数据：以此为节拍，执行完整的预测-补偿-更新循环
        """
        current_time = self.get_clock().now()

        # 如果是第一次收到高频消息，仅初始化时间戳
        if self.last_update_time is None:
            self.last_update_time = current_time
            return

        # 计算时间差
        delta_t = (current_time - self.last_update_time).nanoseconds / 1e9

        # --- 1. 预测步骤 ---
        # 只有在时间前进时才进行预测
        if delta_t > 0:
            self.ekf.predict(delta_t)
            self.ukf.predict(delta_t)
        else:
            # 如果时间差为0或负，则不处理，避免无效计算
            return
        
        # --- 2. 准备测量值 (真实值或补偿值) ---
        # 获取传感器2的真实测量值
        z2 = np.array(msg.data)
        
        # 检查是否有新的传感器1数据
        if self.new_s1_data_available:
            # 如果有，使用真实测量值
            z1_for_ekf = self.last_z1
            z1_for_ukf = self.last_z1
            # 使用后，将标志位复位，防止重复使用旧数据
            self.new_s1_data_available = False
            self.get_logger().info('Updating with REAL S1 data.')
        else:
            # 如果没有，使用“测量补偿”：基于当前预测状态生成伪测量值
            # 注意EKF和UKF的内部状态x可能略有不同，需分开计算
            z1_for_ekf = h1(self.ekf.x)
            z1_for_ukf = h1(self.ukf.x)
            # self.get_logger().info('Updating with COMPENSATED S1 data.') # 这条日志会刷屏，默认关闭

        # --- 3. 更新步骤 ---
        # 每次都使用S1和S2的数据（或补偿数据）进行更新
        self.ekf.update_s1(z1_for_ekf)
        self.ukf.update_s1(z1_for_ukf)
        #此时的self.x已经融合s1的测量数据，接下来再融合s2
        self.ekf.update_s2(z2)
        self.ukf.update_s2(z2)
        
        # --- 4. 更新时间戳并发布结果 ---
        self.last_update_time = current_time
        self.publish_paths()

    def publish_paths(self):
        """将当前估计状态添加到轨迹中并发布"""
        now = self.get_clock().now().to_msg()
        
        # EKF Path
        pose_ekf = PoseStamped()
        pose_ekf.header.stamp = now
        pose_ekf.header.frame_id = "map"
        pose_ekf.pose.position.x = self.ekf.x[0]
        pose_ekf.pose.position.y = self.ekf.x[1]
        self.ekf_path_msg.poses.append(pose_ekf)
        self.ekf_path_pub.publish(self.ekf_path_msg)

        # UKF Path
        pose_ukf = PoseStamped()
        pose_ukf.header.stamp = now
        pose_ukf.header.frame_id = "map"
        pose_ukf.pose.position.x = self.ukf.x[0]
        pose_ukf.pose.position.y = self.ukf.x[1]
        self.ukf_path_msg.poses.append(pose_ukf)
        self.ukf_path_pub.publish(self.ukf_path_msg)

def main(args=None):
    rclpy.init(args=args)
    node = FusionEstimatorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
