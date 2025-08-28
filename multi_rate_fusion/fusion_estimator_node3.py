# fusion_estimator_node.py (with Optimal State Fusion)

import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
import copy

# ... (模型定义 f, h1, h2, Q, R1, R2, M1, M2, L 等保持不变) ...
from scipy.linalg import cholesky
L = 4
Q = np.diag([0.1, 0.1, 0.2, 0.1])**2
M1 = 3
R1 = np.diag([1.0, 1.0, 0.5])**2
M2 = 3
R2 = np.diag([0.5, 0.05, 0.2])**2

def f(x, dt):
    # ...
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
    # ...
    x_pos, y_pos, v, theta = x
    return np.array([x_pos, y_pos, v])

def h2(x):
    # ...
    x_pos, y_pos, v, theta = x
    r = np.sqrt(x_pos**2 + y_pos**2)
    phi = np.arctan2(y_pos, x_pos)
    return np.array([r, phi, v])

# ... (EKF 和 UKF 类的代码保持不变) ...
class ExtendedKalmanFilter:
    # ...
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
    # ...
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
        super().__init__('fusion_estimator_node3')
        
        # --- 初始化状态 ---
        x0 = np.array([1.0, -1.0, 4.5, np.pi / 2.2]) 
        P0 = np.diag([2.0, 2.0, 1.0, 0.5])**2
        
        # NEW: 创建并行的滤波器实例，每个传感器对应一个
        # EKF
        self.ekf_s1 = ExtendedKalmanFilter(x0, P0)
        self.ekf_s2 = ExtendedKalmanFilter(x0, P0)
        self.ekf_fused = ExtendedKalmanFilter(x0, P0) # 用于存储融合结果
        
        # UKF
        self.ukf_s1 = UnscentedKalmanFilter(x0, P0, alpha=1e-3, beta=2, kappa=0)
        self.ukf_s2 = UnscentedKalmanFilter(x0, P0, alpha=1e-3, beta=2, kappa=0)
        self.ukf_fused = UnscentedKalmanFilter(x0, P0, alpha=1e-3, beta=2, kappa=0)

        # --- 初始化时间戳和数据缓存 ---
        self.last_update_time = None
        self.last_z1 = None
        self.new_s1_data_available = False

        # --- 创建Subscriber和Publisher ---
        self.create_subscription(Float64MultiArray, '/sensor1', self.sensor1_callback, 10)
        self.create_subscription(Float64MultiArray, '/sensor2', self.sensor2_callback, 10)
        
        self.ekf_path_pub = self.create_publisher(Path, '/ekf_path', 10)
        self.ukf_path_pub = self.create_publisher(Path, '/ukf_path', 10)
        self.ekf_path_msg = Path()
        self.ukf_path_msg = Path()
        self.ekf_path_msg.header.frame_id = "map"
        self.ukf_path_msg.header.frame_id = "map"

        self.get_logger().info('Fusion estimator node started with Optimal Fusion method.')
        
    def sensor1_callback(self, msg):
        self.get_logger().info('Received and cached fresh S1 data.')
        self.last_z1 = np.array(msg.data)
        self.new_s1_data_available = True
        
    def sensor2_callback(self, msg):
        current_time = self.get_clock().now()
        if self.last_update_time is None:
            self.last_update_time = current_time
            return

        delta_t = (current_time - self.last_update_time).nanoseconds / 1e9
        if delta_t <= 0:
            return
        
        # --- 1. 预测步骤 ---
        # 两个并行的滤波器都向前预测
        self.ekf_s1.predict(delta_t)
        self.ekf_s2.predict(delta_t)
        self.ukf_s1.predict(delta_t)
        self.ukf_s2.predict(delta_t)
        
        # --- 2. 准备测量值 (真实或补偿) ---
        z2 = np.array(msg.data)
        if self.new_s1_data_available:
            z1 = self.last_z1
            self.new_s1_data_available = False
        else:
            # 补偿：S1的测量值用S1滤波器的预测来生成
            z1 = h1(self.ekf_s1.x) # EKF和UKF的补偿值可以通用一个
               # 因为此时还没更新，ekf.x和ukf.x相同都是上个时刻的最终估计值
        # --- 3. 更新步骤 (独立更新) ---
        # S1滤波器只用z1更新，S2滤波器只用z2更新
        self.ekf_s1.update_s1(z1)
        self.ukf_s1.update_s1(z1)
        
        self.ekf_s2.update_s2(z2)
        self.ukf_s2.update_s2(z2)
        
        # --- 4. 融合步骤 ---
        # 对EKF的结果进行融合
        self.fuse_estimates(self.ekf_s1, self.ekf_s2, self.ekf_fused)
        # 对UKF的结果进行融合
        self.fuse_estimates(self.ukf_s1, self.ukf_s2, self.ukf_fused)

        # --- 5. 状态重置 (关键步骤) ---
        # 将融合后的最优估计反馈给两个局部滤波器，作为下一次迭代的起点
        self.reset_filters(self.ekf_s1, self.ekf_s2, self.ekf_fused)
        self.reset_filters(self.ukf_s1, self.ukf_s2, self.ukf_fused)

        # --- 6. 更新时间戳并发布 ---
        self.last_update_time = current_time
        self.publish_paths()

    def fuse_estimates(self, filter1, filter2, fused_filter):
        """使用最优状态融合公式融合两个滤波器的估计结果"""
        x1, P1 = filter1.x, filter1.P
        x2, P2 = filter2.x, filter2.P

        # 计算融合增益 K
        P1_inv = np.linalg.inv(P1 + P2)
        K_fusion = P1 @ P1_inv

        # 计算融合后的状态和协方差
        x_fused = x1 + K_fusion @ (x2 - x1)
        P_fused = (np.eye(L) - K_fusion) @ P1

        # 将结果存入融合滤波器对象
        fused_filter.x = x_fused
        fused_filter.P = P_fused

    def reset_filters(self, filter1, filter2, fused_filter):
        """将融合结果反馈给局部滤波器"""
        # 使用copy()确保是值传递，而不是引用传递
        fused_x = copy.copy(fused_filter.x)
        fused_P = copy.copy(fused_filter.P)
        
        filter1.x, filter1.P = fused_x, fused_P
        filter2.x, filter2.P = fused_x, fused_P

    def publish_paths(self):
        """发布融合后的轨迹"""
        now = self.get_clock().now().to_msg()
        
        # EKF Path (发布融合后的结果)
        pose_ekf = PoseStamped()
        pose_ekf.header.stamp = now
        pose_ekf.header.frame_id = "map"
        pose_ekf.pose.position.x = self.ekf_fused.x[0]
        pose_ekf.pose.position.y = self.ekf_fused.x[1]
        self.ekf_path_msg.poses.append(pose_ekf)
        self.ekf_path_pub.publish(self.ekf_path_msg)

        # UKF Path (发布融合后的结果)
        pose_ukf = PoseStamped()
        pose_ukf.header.stamp = now
        pose_ukf.header.frame_id = "map"
        pose_ukf.pose.position.x = self.ukf_fused.x[0]
        pose_ukf.pose.position.y = self.ukf_fused.x[1]
        self.ukf_path_msg.poses.append(pose_ukf)
        self.ukf_path_pub.publish(self.ukf_path_msg)

# ... (main 和 if __name__ == '__main__' 保持不变) ...
def main(args=None):
    rclpy.init(args=args)
    node = FusionEstimatorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
