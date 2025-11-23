"""
可视化评估工具实现

该模块实现了流场数据的可视化评估工具，包括：
1. 流线图和等值面可视化
2. 速度矢量场对比显示
3. 工程指标计算(升阻力系数)
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from torch_geometric.data import Data
from typing import Dict, List, Optional, Tuple, Union, Any
import os
from pathlib import Path

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from mayavi import mlab
    MAYAVI_AVAILABLE = True
except ImportError:
    MAYAVI_AVAILABLE = False


class FlowFieldVisualizer:
    """流场可视化器"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 150):
        """
        初始化流场可视化器
        
        Args:
            figsize: 图像大小
            dpi: 分辨率
        """
        self.figsize = figsize
        self.dpi = dpi
        
        # 设置matplotlib样式
        plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
        sns.set_palette("husl")
    
    def plot_velocity_field(self, graph: Data, title: str = "Velocity Field",
                           save_path: Optional[str] = None, 
                           subsample: int = 1) -> plt.Figure:
        """
        绘制速度矢量场
        
        Args:
            graph: 图数据
            title: 图标题
            save_path: 保存路径
            subsample: 子采样率（每subsample个点显示一个箭头）
            
        Returns:
            matplotlib图像对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 提取位置和速度
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            # 如果没有位置信息，使用节点索引创建简单布局
            num_nodes = graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes)),
                np.zeros(num_nodes)
            ])
        
        # 提取速度（假设前3个特征是速度分量）
        velocity = graph.x[:, :3].detach().cpu().numpy()
        
        # 子采样
        indices = np.arange(0, len(pos), subsample)
        pos_sub = pos[indices]
        vel_sub = velocity[indices]
        
        # 计算速度大小
        vel_magnitude = np.linalg.norm(vel_sub, axis=1)
        
        # 绘制速度矢量
        if pos.shape[1] >= 2:  # 2D或3D数据
            x, y = pos_sub[:, 0], pos_sub[:, 1]
            u, v = vel_sub[:, 0], vel_sub[:, 1]
            
            # 使用颜色表示速度大小
            quiver = ax.quiver(x, y, u, v, vel_magnitude, 
                             scale_units='xy', scale=1, alpha=0.7,
                             cmap='viridis', width=0.003)
            
            # 添加颜色条
            cbar = plt.colorbar(quiver, ax=ax)
            cbar.set_label('Velocity Magnitude')
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_velocity_comparison(self, pred_graph: Data, target_graph: Data,
                               save_path: Optional[str] = None,
                               subsample: int = 1) -> plt.Figure:
        """
        绘制速度场对比
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            save_path: 保存路径
            subsample: 子采样率
            
        Returns:
            matplotlib图像对象
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=self.dpi)
        
        # 预测速度场
        self._plot_single_velocity_field(pred_graph, axes[0], "Predicted Velocity Field", subsample)
        
        # 真实速度场
        self._plot_single_velocity_field(target_graph, axes[1], "Target Velocity Field", subsample)
        
        # 误差场
        self._plot_velocity_error_field(pred_graph, target_graph, axes[2], "Velocity Error Field", subsample)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def _plot_single_velocity_field(self, graph: Data, ax: plt.Axes, 
                                   title: str, subsample: int = 1):
        """绘制单个速度场"""
        # 提取位置和速度
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            num_nodes = graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes)),
                np.zeros(num_nodes)
            ])
        
        velocity = graph.x[:, :3].detach().cpu().numpy()
        
        # 子采样
        indices = np.arange(0, len(pos), subsample)
        pos_sub = pos[indices]
        vel_sub = velocity[indices]
        
        # 计算速度大小
        vel_magnitude = np.linalg.norm(vel_sub, axis=1)
        
        if pos.shape[1] >= 2:
            x, y = pos_sub[:, 0], pos_sub[:, 1]
            u, v = vel_sub[:, 0], vel_sub[:, 1]
            
            quiver = ax.quiver(x, y, u, v, vel_magnitude, 
                             scale_units='xy', scale=1, alpha=0.7,
                             cmap='viridis', width=0.003)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def _plot_velocity_error_field(self, pred_graph: Data, target_graph: Data,
                                  ax: plt.Axes, title: str, subsample: int = 1):
        """绘制速度误差场"""
        # 提取位置
        if hasattr(pred_graph, 'pos') and pred_graph.pos is not None:
            pos = pred_graph.pos.detach().cpu().numpy()
        else:
            num_nodes = pred_graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes)),
                np.zeros(num_nodes)
            ])
        
        # 计算速度误差
        pred_vel = pred_graph.x[:, :3].detach().cpu().numpy()
        target_vel = target_graph.x[:, :3].detach().cpu().numpy()
        vel_error = pred_vel - target_vel
        
        # 子采样
        indices = np.arange(0, len(pos), subsample)
        pos_sub = pos[indices]
        error_sub = vel_error[indices]
        
        # 计算误差大小
        error_magnitude = np.linalg.norm(error_sub, axis=1)
        
        if pos.shape[1] >= 2:
            x, y = pos_sub[:, 0], pos_sub[:, 1]
            u, v = error_sub[:, 0], error_sub[:, 1]
            
            quiver = ax.quiver(x, y, u, v, error_magnitude, 
                             scale_units='xy', scale=1, alpha=0.7,
                             cmap='Reds', width=0.003)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def plot_pressure_contour(self, graph: Data, title: str = "Pressure Contour",
                             save_path: Optional[str] = None,
                             levels: int = 20) -> plt.Figure:
        """
        绘制压力等值线图
        
        Args:
            graph: 图数据
            title: 图标题
            save_path: 保存路径
            levels: 等值线数量
            
        Returns:
            matplotlib图像对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 提取位置和压力
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            num_nodes = graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes))
            ])
        
        # 假设第4个特征是压力，如果没有则使用速度大小
        if graph.x.size(1) >= 4:
            pressure = graph.x[:, 3].detach().cpu().numpy()
        else:
            velocity = graph.x[:, :3].detach().cpu().numpy()
            pressure = np.linalg.norm(velocity, axis=1)
        
        if pos.shape[1] >= 2:
            # 创建网格进行插值
            x, y = pos[:, 0], pos[:, 1]
            
            # 散点图显示压力分布
            scatter = ax.scatter(x, y, c=pressure, cmap='coolwarm', 
                               s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
            
            # 添加颜色条
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Pressure')
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_streamlines(self, graph: Data, title: str = "Streamlines",
                        save_path: Optional[str] = None,
                        density: float = 1.0) -> plt.Figure:
        """
        绘制流线图
        
        Args:
            graph: 图数据
            title: 图标题
            save_path: 保存路径
            density: 流线密度
            
        Returns:
            matplotlib图像对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 提取位置和速度
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            num_nodes = graph.x.size(0)
            grid_size = int(np.sqrt(num_nodes))
            pos = np.column_stack([
                np.arange(num_nodes) % grid_size,
                np.arange(num_nodes) // grid_size
            ])
        
        velocity = graph.x[:, :3].detach().cpu().numpy()
        
        if pos.shape[1] >= 2:
            x, y = pos[:, 0], pos[:, 1]
            u, v = velocity[:, 0], velocity[:, 1]
            
            # 创建规则网格进行插值
            grid_size = int(np.sqrt(len(x)))
            if len(x) == grid_size * grid_size:
                # 如果是规则网格
                X = x.reshape(grid_size, grid_size)
                Y = y.reshape(grid_size, grid_size)
                U = u.reshape(grid_size, grid_size)
                V = v.reshape(grid_size, grid_size)
                
                # 绘制流线
                ax.streamplot(X, Y, U, V, density=density, color='blue', alpha=0.7)
            else:
                # 如果是不规则网格，使用箭头图代替
                vel_magnitude = np.linalg.norm(velocity[:, :2], axis=1)
                quiver = ax.quiver(x, y, u, v, vel_magnitude, 
                                 scale_units='xy', scale=1, alpha=0.7,
                                 cmap='viridis', width=0.003)
                
                cbar = plt.colorbar(quiver, ax=ax)
                cbar.set_label('Velocity Magnitude')
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
        
        return fig


class EngineeringMetricsCalculator:
    """工程指标计算器"""
    
    def __init__(self, reference_velocity: float = 1.0, 
                 reference_density: float = 1.0,
                 reference_area: float = 1.0):
        """
        初始化工程指标计算器
        
        Args:
            reference_velocity: 参考速度
            reference_density: 参考密度
            reference_area: 参考面积
        """
        self.ref_velocity = reference_velocity
        self.ref_density = reference_density
        self.ref_area = reference_area
    
    def compute_drag_coefficient(self, graph: Data, 
                               body_nodes: Optional[torch.Tensor] = None) -> float:
        """
        计算阻力系数
        
        Args:
            graph: 图数据
            body_nodes: 物体表面节点索引
            
        Returns:
            阻力系数
        """
        # 简化的阻力系数计算
        # 在实际应用中，需要根据具体的边界条件和压力分布计算
        
        if body_nodes is None:
            # 如果没有指定物体节点，使用所有节点
            body_nodes = torch.arange(graph.x.size(0))
        
        # 提取压力（假设第4个特征是压力）
        if graph.x.size(1) >= 4:
            pressure = graph.x[body_nodes, 3]
        else:
            # 如果没有压力，使用速度大小的平方作为动压
            velocity = graph.x[body_nodes, :3]
            pressure = 0.5 * self.ref_density * torch.sum(velocity**2, dim=1)
        
        # 简化的阻力计算（沿x方向的压力积分）
        drag_force = torch.sum(pressure)  # 简化计算
        
        # 阻力系数
        dynamic_pressure = 0.5 * self.ref_density * self.ref_velocity**2
        drag_coefficient = drag_force / (dynamic_pressure * self.ref_area)
        
        return drag_coefficient.item()
    
    def compute_lift_coefficient(self, graph: Data,
                               body_nodes: Optional[torch.Tensor] = None) -> float:
        """
        计算升力系数
        
        Args:
            graph: 图数据
            body_nodes: 物体表面节点索引
            
        Returns:
            升力系数
        """
        if body_nodes is None:
            body_nodes = torch.arange(graph.x.size(0))
        
        # 提取压力
        if graph.x.size(1) >= 4:
            pressure = graph.x[body_nodes, 3]
        else:
            velocity = graph.x[body_nodes, :3]
            pressure = 0.5 * self.ref_density * torch.sum(velocity**2, dim=1)
        
        # 简化的升力计算（沿y方向的压力积分）
        lift_force = torch.sum(pressure)  # 简化计算
        
        # 升力系数
        dynamic_pressure = 0.5 * self.ref_density * self.ref_velocity**2
        lift_coefficient = lift_force / (dynamic_pressure * self.ref_area)
        
        return lift_coefficient.item()
    
    def compute_pressure_coefficient(self, graph: Data,
                                   reference_pressure: Optional[float] = None) -> torch.Tensor:
        """
        计算压力系数
        
        Args:
            graph: 图数据
            reference_pressure: 参考压力
            
        Returns:
            压力系数分布
        """
        # 提取压力
        if graph.x.size(1) >= 4:
            pressure = graph.x[:, 3]
        else:
            velocity = graph.x[:, :3]
            pressure = 0.5 * self.ref_density * torch.sum(velocity**2, dim=1)
        
        if reference_pressure is None:
            reference_pressure = torch.mean(pressure).item()
        
        # 动压
        dynamic_pressure = 0.5 * self.ref_density * self.ref_velocity**2
        
        # 压力系数
        cp = (pressure - reference_pressure) / dynamic_pressure
        
        return cp
    
    def compute_wall_shear_stress(self, graph: Data,
                                 wall_nodes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算壁面剪切应力（简化版本）
        
        Args:
            graph: 图数据
            wall_nodes: 壁面节点索引
            
        Returns:
            壁面剪切应力
        """
        if wall_nodes is None:
            wall_nodes = torch.arange(min(10, graph.x.size(0)))  # 取前10个节点作为壁面
        
        # 简化的剪切应力计算
        velocity = graph.x[wall_nodes, :3]
        velocity_gradient = torch.gradient(velocity, dim=0)[0]
        
        # 假设粘度为常数
        viscosity = 1e-3
        shear_stress = viscosity * torch.norm(velocity_gradient, dim=1)
        
        return shear_stress


class ComprehensiveVisualizer:
    """综合可视化器"""
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10), dpi: int = 150):
        """
        初始化综合可视化器
        
        Args:
            figsize: 图像大小
            dpi: 分辨率
        """
        self.flow_visualizer = FlowFieldVisualizer(figsize, dpi)
        self.engineering_calculator = EngineeringMetricsCalculator()
    
    def create_comprehensive_report(self, pred_graph: Data, target_graph: Data,
                                  save_dir: str = "./visualization_results") -> Dict[str, Any]:
        """
        创建综合可视化报告
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            save_dir: 保存目录
            
        Returns:
            报告信息字典
        """
        # 创建保存目录
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        report = {}
        
        # 1. 速度场对比
        print("Generating velocity field comparison...")
        vel_fig = self.flow_visualizer.plot_velocity_comparison(
            pred_graph, target_graph, 
            save_path=str(save_path / "velocity_comparison.png")
        )
        plt.close(vel_fig)
        report['velocity_comparison'] = str(save_path / "velocity_comparison.png")
        
        # 2. 压力等值线对比
        print("Generating pressure contour comparison...")
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 预测压力
        self._plot_pressure_on_axis(pred_graph, axes[0], "Predicted Pressure")
        
        # 真实压力
        self._plot_pressure_on_axis(target_graph, axes[1], "Target Pressure")
        
        plt.tight_layout()
        pressure_path = str(save_path / "pressure_comparison.png")
        plt.savefig(pressure_path, bbox_inches='tight', dpi=150)
        plt.close()
        report['pressure_comparison'] = pressure_path
        
        # 3. 流线图对比
        print("Generating streamline comparison...")
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        self._plot_streamlines_on_axis(pred_graph, axes[0], "Predicted Streamlines")
        self._plot_streamlines_on_axis(target_graph, axes[1], "Target Streamlines")
        
        plt.tight_layout()
        streamline_path = str(save_path / "streamline_comparison.png")
        plt.savefig(streamline_path, bbox_inches='tight', dpi=150)
        plt.close()
        report['streamline_comparison'] = streamline_path
        
        # 4. 工程指标计算
        print("Computing engineering metrics...")
        pred_drag = self.engineering_calculator.compute_drag_coefficient(pred_graph)
        target_drag = self.engineering_calculator.compute_drag_coefficient(target_graph)
        
        pred_lift = self.engineering_calculator.compute_lift_coefficient(pred_graph)
        target_lift = self.engineering_calculator.compute_lift_coefficient(target_graph)
        
        engineering_metrics = {
            'predicted_drag_coefficient': pred_drag,
            'target_drag_coefficient': target_drag,
            'drag_coefficient_error': abs(pred_drag - target_drag),
            'predicted_lift_coefficient': pred_lift,
            'target_lift_coefficient': target_lift,
            'lift_coefficient_error': abs(pred_lift - target_lift)
        }
        
        report['engineering_metrics'] = engineering_metrics
        
        # 5. 保存工程指标报告
        metrics_path = str(save_path / "engineering_metrics.txt")
        with open(metrics_path, 'w') as f:
            f.write("Engineering Metrics Report\n")
            f.write("=" * 30 + "\n\n")
            for key, value in engineering_metrics.items():
                f.write(f"{key}: {value:.6f}\n")
        
        report['metrics_file'] = metrics_path
        
        print(f"Comprehensive visualization report saved to {save_dir}")
        return report
    
    def _plot_pressure_on_axis(self, graph: Data, ax: plt.Axes, title: str):
        """在指定轴上绘制压力分布"""
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            num_nodes = graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes))
            ])
        
        if graph.x.size(1) >= 4:
            pressure = graph.x[:, 3].detach().cpu().numpy()
        else:
            velocity = graph.x[:, :3].detach().cpu().numpy()
            pressure = np.linalg.norm(velocity, axis=1)
        
        if pos.shape[1] >= 2:
            x, y = pos[:, 0], pos[:, 1]
            scatter = ax.scatter(x, y, c=pressure, cmap='coolwarm', 
                               s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    def _plot_streamlines_on_axis(self, graph: Data, ax: plt.Axes, title: str):
        """在指定轴上绘制流线"""
        if hasattr(graph, 'pos') and graph.pos is not None:
            pos = graph.pos.detach().cpu().numpy()
        else:
            num_nodes = graph.x.size(0)
            pos = np.column_stack([
                np.arange(num_nodes) % int(np.sqrt(num_nodes)),
                np.arange(num_nodes) // int(np.sqrt(num_nodes))
            ])
        
        velocity = graph.x[:, :3].detach().cpu().numpy()
        
        if pos.shape[1] >= 2:
            x, y = pos[:, 0], pos[:, 1]
            u, v = velocity[:, 0], velocity[:, 1]
            
            vel_magnitude = np.linalg.norm(velocity[:, :2], axis=1)
            quiver = ax.quiver(x, y, u, v, vel_magnitude, 
                             scale_units='xy', scale=1, alpha=0.7,
                             cmap='viridis', width=0.003)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')


if __name__ == "__main__":
    # 测试代码
    print("Testing Visualization Tools...")
    
    # 创建测试数据
    num_nodes = 100
    input_dim = 4
    
    # 创建规则网格位置
    grid_size = int(np.sqrt(num_nodes))
    x_coords = np.tile(np.arange(grid_size), grid_size)
    y_coords = np.repeat(np.arange(grid_size), grid_size)
    pos = torch.tensor(np.column_stack([x_coords, y_coords, np.zeros(num_nodes)]), dtype=torch.float32)
    
    # 创建测试速度场（简单的涡流）
    x_center, y_center = grid_size // 2, grid_size // 2
    u = -(pos[:, 1] - y_center) * 0.1
    v = (pos[:, 0] - x_center) * 0.1
    w = torch.zeros(num_nodes)
    p = torch.randn(num_nodes) * 0.1  # 随机压力
    
    x_pred = torch.stack([u, v, w, p], dim=1)
    x_target = x_pred + torch.randn_like(x_pred) * 0.05  # 添加小噪声
    
    edge_list = []
    for i in range(grid_size):
        for j in range(grid_size):
            node_id = i * grid_size + j
            # 连接相邻节点
            if j < grid_size - 1:  # 右邻居
                edge_list.append([node_id, node_id + 1])
            if i < grid_size - 1:  # 下邻居
                edge_list.append([node_id, node_id + grid_size])
    
    edge_index = torch.tensor(edge_list).T
    
    pred_graph = Data(x=x_pred, edge_index=edge_index, pos=pos)
    target_graph = Data(x=x_target, edge_index=edge_index, pos=pos)
    
    # 测试可视化器
    print("Testing flow field visualizer...")
    visualizer = FlowFieldVisualizer(figsize=(10, 8))
    
    # 测试速度场可视化
    vel_fig = visualizer.plot_velocity_field(pred_graph, "Test Velocity Field")
    plt.close(vel_fig)
    print("✓ Velocity field visualization test completed")
    
    # 测试压力等值线
    pressure_fig = visualizer.plot_pressure_contour(pred_graph, "Test Pressure Contour")
    plt.close(pressure_fig)
    print("✓ Pressure contour visualization test completed")
    
    # 测试工程指标计算器
    print("Testing engineering metrics calculator...")
    eng_calc = EngineeringMetricsCalculator()
    
    drag_coeff = eng_calc.compute_drag_coefficient(pred_graph)
    lift_coeff = eng_calc.compute_lift_coefficient(pred_graph)
    
    print(f"Drag coefficient: {drag_coeff:.6f}")
    print(f"Lift coefficient: {lift_coeff:.6f}")
    print("✓ Engineering metrics calculation test completed")
    
    # 测试综合可视化器
    print("Testing comprehensive visualizer...")
    comp_visualizer = ComprehensiveVisualizer()
    
    # 创建临时目录进行测试
    import tempfile
    import shutil
    
    with tempfile.TemporaryDirectory() as temp_dir:
        report = comp_visualizer.create_comprehensive_report(
            pred_graph, target_graph, save_dir=temp_dir
        )
        
        print("Generated files:")
        for key, path in report.items():
            if isinstance(path, str) and os.path.exists(path):
                print(f"  {key}: {os.path.basename(path)}")
    
    print("✓ Comprehensive visualization test completed")
    print("✓ Visualization Tools test completed successfully!")