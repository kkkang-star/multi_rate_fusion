# ground_truth_and_sensors_node.py

import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
import time

# ==============================================================================
# 从原代码中复制系统模型和噪声定义
# ==============================================================================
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

class GroundTruthAndSensorsNode(Node):
    def __init__(self):
        super().__init__('ground_truth_and_sensors_node')
        
        # --- 参数定义 ---
        self.declare_parameter('sim_dt', 0.01)
        self.declare_parameter('freq_s1', 5.0)
        self.declare_parameter('freq_s2', 20.0)

        # 获取参数
        self.sim_dt = self.get_parameter('sim_dt').get_parameter_value().double_value
        freq_s1 = self.get_parameter('freq_s1').get_parameter_value().double_value
        freq_s2 = self.get_parameter('freq_s2').get_parameter_value().double_value
        
        # 计算采样周期
        self.dt_s1 = 1.0 / freq_s1
        self.dt_s2 = 1.0 / freq_s2

        # --- 初始化真实状态 ---
        self.x_true = np.array([0.0, 0.0, 5.0, np.pi / 2])
        self.get_logger().info('Ground truth simulator started.')

        # --- 创建Publisher ---
        # 发布两个传感器的测量值
        self.sensor1_pub = self.create_publisher(Float64MultiArray, '/sensor1', 10)
        self.sensor2_pub = self.create_publisher(Float64MultiArray, '/sensor2', 10)
        # 发布真实轨迹用于可视化对比
        self.true_path_pub = self.create_publisher(Path, '/ground_truth_path', 10)
        self.true_path_msg = Path()
        self.true_path_msg.header.frame_id = "map" # RViz中需要一个固定的参考系

        # --- 创建定时器 ---
        # 主循环定时器，用于更新真实状态
        self.world_timer = self.create_timer(self.sim_dt, self.world_step)
        # 传感器1的定时器，按其频率触发回调
        self.sensor1_timer = self.create_timer(self.dt_s1, self.sensor1_callback)
        # 传感器2的定时器
        self.sensor2_timer = self.create_timer(self.dt_s2, self.sensor2_callback)

    def world_step(self):
        """这个函数以高频率(100Hz)运行，模拟真实世界的连续演化"""
        # 计算真实状态的下一步
        w = np.random.multivariate_normal(np.zeros(L), Q * self.sim_dt)
        self.x_true = f(self.x_true, self.sim_dt)
        
        # 更新并发布真实轨迹
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = "map"
        pose.pose.position.x = self.x_true[0]
        pose.pose.position.y = self.x_true[1]
        self.true_path_msg.poses.append(pose)
        self.true_path_pub.publish(self.true_path_msg)

    def sensor1_callback(self):
        """这个函数以传感器1的频率(5Hz)运行"""
        # 生成带噪声的测量值
        v1 = np.random.multivariate_normal(np.zeros(M1), R1)
        z1_meas = h1(self.x_true) + v1
        
        # 创建消息并发布
        msg = Float64MultiArray()
        msg.data = z1_meas.tolist()
        self.sensor1_pub.publish(msg)
        self.get_logger().info(f'Published S1 data at t={time.time():.2f}')

    def sensor2_callback(self):
        """这个函数以传感器2的频率(20Hz)运行"""
        v2 = np.random.multivariate_normal(np.zeros(M2), R2)
        z2_meas = h2(self.x_true) + v2
        
        msg = Float64MultiArray()
        msg.data = z2_meas.tolist()
        self.sensor2_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = GroundTruthAndSensorsNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
