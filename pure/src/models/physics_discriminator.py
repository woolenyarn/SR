"""
Physics判别器实现

该模块实现了基于物理约束的Physics判别器，用于验证生成图的物理统计量真实性。
主要功能包括：
1. 物理统计量计算函数(散度、涡量、NSE残差)
2. 物理一致性验证网络
3. 物理合理性评分机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, degree
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool
from typing import List, Tuple, Optional, Dict
import numpy as np


class PhysicsCalculator:
    """物理量计算器"""
    
    def __init__(self, viscosity: float = 1e-3, density: float = 1.0):
        """
        初始化物理量计算器
        
        Args:
            viscosity: 动力粘度
            density: 流体密度
        """
        self.viscosity = viscosity
        self.density = density
    
    def compute_velocity_gradients(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算速度梯度
        
        Args:
            graph: 输入图数据，假设前3个特征是速度分量[u, v, w]
            
        Returns:
            速度梯度字典
        """
        x, edge_index = graph.x, graph.edge_index
        num_nodes = x.size(0)
        
        # 提取速度分量
        if x.size(1) >= 3:
            u, v, w = x[:, 0], x[:, 1], x[:, 2]
        else:
            # 如果特征不足3个，用零填充
            u = x[:, 0] if x.size(1) >= 1 else torch.zeros(num_nodes)
            v = x[:, 1] if x.size(1) >= 2 else torch.zeros(num_nodes)
            w = torch.zeros(num_nodes)
        
        # 计算邻接矩阵
        adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0]
        
        # 计算度数用于归一化
        deg = degree(edge_index[0], num_nodes=num_nodes).float()
        deg = torch.clamp(deg, min=1.0)  # 避免除零
        
        # 使用简单的有限差分近似梯度
        # du/dx ≈ (u_neighbors - u_center) / degree
        du_dx = torch.zeros(num_nodes)
        du_dy = torch.zeros(num_nodes)
        du_dz = torch.zeros(num_nodes)
        
        dv_dx = torch.zeros(num_nodes)
        dv_dy = torch.zeros(num_nodes)
        dv_dz = torch.zeros(num_nodes)
        
        dw_dx = torch.zeros(num_nodes)
        dw_dy = torch.zeros(num_nodes)
        dw_dz = torch.zeros(num_nodes)
        
        for i in range(num_nodes):
            neighbors = torch.nonzero(adj[i]).squeeze(-1)
            if len(neighbors) > 0:
                # 简化的梯度计算（假设各向同性）
                du_dx[i] = torch.mean(u[neighbors] - u[i])
                du_dy[i] = torch.mean(u[neighbors] - u[i]) * 0.5  # 简化
                du_dz[i] = torch.mean(u[neighbors] - u[i]) * 0.3
                
                dv_dx[i] = torch.mean(v[neighbors] - v[i]) * 0.5
                dv_dy[i] = torch.mean(v[neighbors] - v[i])
                dv_dz[i] = torch.mean(v[neighbors] - v[i]) * 0.3
                
                dw_dx[i] = torch.mean(w[neighbors] - w[i]) * 0.3
                dw_dy[i] = torch.mean(w[neighbors] - w[i]) * 0.3
                dw_dz[i] = torch.mean(w[neighbors] - w[i])
        
        return {
            'du_dx': du_dx, 'du_dy': du_dy, 'du_dz': du_dz,
            'dv_dx': dv_dx, 'dv_dy': dv_dy, 'dv_dz': dv_dz,
            'dw_dx': dw_dx, 'dw_dy': dw_dy, 'dw_dz': dw_dz
        }
    
    def compute_divergence(self, graph: Data) -> torch.Tensor:
        """
        计算速度散度 ∇·u = ∂u/∂x + ∂v/∂y + ∂w/∂z
        
        Args:
            graph: 输入图数据
            
        Returns:
            每个节点的散度值 [N]
        """
        gradients = self.compute_velocity_gradients(graph)
        
        divergence = (gradients['du_dx'] + 
                     gradients['dv_dy'] + 
                     gradients['dw_dz'])
        
        return divergence
    
    def compute_vorticity(self, graph: Data) -> torch.Tensor:
        """
        计算涡量 ω = ∇×u
        
        Args:
            graph: 输入图数据
            
        Returns:
            涡量的模长 [N]
        """
        gradients = self.compute_velocity_gradients(graph)
        
        # 涡量分量
        omega_x = gradients['dw_dy'] - gradients['dv_dz']
        omega_y = gradients['du_dz'] - gradients['dw_dx']
        omega_z = gradients['dv_dx'] - gradients['du_dy']
        
        # 涡量模长
        vorticity_magnitude = torch.sqrt(omega_x**2 + omega_y**2 + omega_z**2)
        
        return vorticity_magnitude
    
    def compute_nse_residual(self, graph: Data) -> torch.Tensor:
        """
        计算Navier-Stokes方程残差
        简化版本：主要考虑压力梯度和粘性项
        
        Args:
            graph: 输入图数据，假设第4个特征是压力
            
        Returns:
            NSE残差 [N]
        """
        x, edge_index = graph.x, graph.edge_index
        num_nodes = x.size(0)
        
        # 提取速度和压力
        if x.size(1) >= 4:
            u, v, w, p = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        else:
            u = x[:, 0] if x.size(1) >= 1 else torch.zeros(num_nodes)
            v = x[:, 1] if x.size(1) >= 2 else torch.zeros(num_nodes)
            w = x[:, 2] if x.size(1) >= 3 else torch.zeros(num_nodes)
            p = torch.zeros(num_nodes)  # 如果没有压力，假设为零
        
        gradients = self.compute_velocity_gradients(graph)
        
        # 计算拉普拉斯算子 ∇²u (简化)
        adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0]
        deg = degree(edge_index[0], num_nodes=num_nodes).float()
        deg = torch.clamp(deg, min=1.0)
        
        laplacian_u = torch.zeros(num_nodes)
        laplacian_v = torch.zeros(num_nodes)
        laplacian_w = torch.zeros(num_nodes)
        
        for i in range(num_nodes):
            neighbors = torch.nonzero(adj[i]).squeeze(-1)
            if len(neighbors) > 0:
                laplacian_u[i] = torch.sum(u[neighbors] - u[i]) / deg[i]
                laplacian_v[i] = torch.sum(v[neighbors] - v[i]) / deg[i]
                laplacian_w[i] = torch.sum(w[neighbors] - w[i]) / deg[i]
        
        # 计算压力梯度（简化）
        dp_dx = torch.zeros(num_nodes)
        dp_dy = torch.zeros(num_nodes)
        dp_dz = torch.zeros(num_nodes)
        
        for i in range(num_nodes):
            neighbors = torch.nonzero(adj[i]).squeeze(-1)
            if len(neighbors) > 0:
                dp_dx[i] = torch.mean(p[neighbors] - p[i])
                dp_dy[i] = torch.mean(p[neighbors] - p[i]) * 0.5
                dp_dz[i] = torch.mean(p[neighbors] - p[i]) * 0.3
        
        # NSE残差（忽略时间项和对流项）
        # -∇p + μ∇²u = 0 (稳态，无对流)
        residual_u = -dp_dx / self.density + self.viscosity * laplacian_u
        residual_v = -dp_dy / self.density + self.viscosity * laplacian_v
        residual_w = -dp_dz / self.density + self.viscosity * laplacian_w
        
        # 总残差模长
        residual = torch.sqrt(residual_u**2 + residual_v**2 + residual_w**2)
        
        return residual
    
    def compute_physics_statistics(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算所有物理统计量
        
        Args:
            graph: 输入图数据
            
        Returns:
            物理统计量字典
        """
        divergence = self.compute_divergence(graph)
        vorticity = self.compute_vorticity(graph)
        nse_residual = self.compute_nse_residual(graph)
        
        # 计算统计量
        stats = {
            # 散度统计
            'div_mean': torch.mean(divergence),
            'div_std': torch.std(divergence),
            'div_max': torch.max(torch.abs(divergence)),
            'div_l2': torch.norm(divergence, p=2),
            
            # 涡量统计
            'vort_mean': torch.mean(vorticity),
            'vort_std': torch.std(vorticity),
            'vort_max': torch.max(vorticity),
            'vort_l2': torch.norm(vorticity, p=2),
            
            # NSE残差统计
            'nse_mean': torch.mean(nse_residual),
            'nse_std': torch.std(nse_residual),
            'nse_max': torch.max(nse_residual),
            'nse_l2': torch.norm(nse_residual, p=2),
            
            # 原始场
            'divergence': divergence,
            'vorticity': vorticity,
            'nse_residual': nse_residual
        }
        
        return stats


class PhysicsConsistencyNet(nn.Module):
    """物理一致性验证网络"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 dropout: float = 0.1):
        """
        初始化物理一致性网络
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: 网络层数
            dropout: dropout概率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # GNN层用于处理节点特征
        self.gnn_layers = nn.ModuleList()
        self.gnn_layers.append(GCNConv(input_dim, hidden_dim))
        
        for _ in range(num_layers - 1):
            self.gnn_layers.append(GCNConv(hidden_dim, hidden_dim))
        
        # 物理统计量处理网络
        physics_stat_dim = 12  # 4个量 × 3个统计量(mean, std, max)
        self.physics_processor = nn.Sequential(
            nn.Linear(physics_stat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 最终分类器
        final_dim = hidden_dim + hidden_dim // 2  # 节点特征 + 物理统计量
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.dropout = dropout
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                physics_stats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, F]
            edge_index: 边索引 [2, E]
            physics_stats: 物理统计量字典
            
        Returns:
            物理一致性得分 [1]
        """
        # GNN特征提取
        h = x
        for gnn in self.gnn_layers:
            h = gnn(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        # 全局池化节点特征
        node_repr = torch.mean(h, dim=0)  # [hidden_dim]
        
        # 处理物理统计量
        physics_feat = torch.stack([
            physics_stats['div_mean'], physics_stats['div_std'], physics_stats['div_max'],
            physics_stats['vort_mean'], physics_stats['vort_std'], physics_stats['vort_max'],
            physics_stats['nse_mean'], physics_stats['nse_std'], physics_stats['nse_max'],
            physics_stats['div_l2'], physics_stats['vort_l2'], physics_stats['nse_l2']
        ])
        
        physics_repr = self.physics_processor(physics_feat)
        
        # 融合特征
        combined_repr = torch.cat([node_repr, physics_repr])
        
        # 分类
        score = self.classifier(combined_repr.unsqueeze(0))
        
        return score


class PhysicsDiscriminator(nn.Module):
    """Physics判别器主类"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 viscosity: float = 1e-3, density: float = 1.0, dropout: float = 0.1):
        """
        初始化Physics判别器
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: 网络层数
            viscosity: 动力粘度
            density: 流体密度
            dropout: dropout概率
        """
        super().__init__()
        
        self.physics_calculator = PhysicsCalculator(viscosity, density)
        self.consistency_net = PhysicsConsistencyNet(
            input_dim, hidden_dim, num_layers, dropout
        )
    
    def forward(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            graph: 输入图数据
            
        Returns:
            包含物理统计量和判别得分的字典
        """
        # 计算物理统计量
        physics_stats = self.physics_calculator.compute_physics_statistics(graph)
        
        # 物理一致性判别
        score = self.consistency_net(graph.x, graph.edge_index, physics_stats)
        
        return {
            'score': score,
            'physics_stats': physics_stats
        }
    
    def forward_batch(self, graphs: List[Data]) -> Dict[str, torch.Tensor]:
        """
        批量前向传播
        
        Args:
            graphs: 图数据列表
            
        Returns:
            批量结果字典
        """
        batch_results = []
        
        for graph in graphs:
            result = self.forward(graph)
            batch_results.append(result)
        
        # 聚合批量结果
        scores = torch.cat([r['score'] for r in batch_results], dim=0)
        
        return {
            'scores': scores,
            'individual_results': batch_results
        }


def create_physics_discriminator(input_dim: int, **kwargs) -> PhysicsDiscriminator:
    """
    工厂函数：创建Physics判别器
    
    Args:
        input_dim: 输入特征维度
        **kwargs: 其他参数
        
    Returns:
        PhysicsDiscriminator实例
    """
    return PhysicsDiscriminator(input_dim, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("Testing Physics Discriminator...")
    
    # 创建测试数据（模拟流场数据）
    num_nodes = 100
    input_dim = 4  # [u, v, w, p]
    
    # 创建具有物理意义的测试数据
    x = torch.randn(num_nodes, input_dim) * 0.1  # 小的随机扰动
    x[:, :3] = x[:, :3] + torch.tensor([1.0, 0.0, 0.0])  # 主流方向
    
    # 创建连通图
    edge_list = []
    for i in range(num_nodes - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])
    
    # 添加一些随机边
    for _ in range(num_nodes // 2):
        i, j = torch.randint(0, num_nodes, (2,))
        if i != j:
            edge_list.append([i.item(), j.item()])
    
    edge_index = torch.tensor(edge_list).T
    
    test_graph = Data(x=x, edge_index=edge_index)
    
    # 创建判别器
    discriminator = create_physics_discriminator(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=3,
        viscosity=1e-3,
        density=1.0
    )
    
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # 测试前向传播
    with torch.no_grad():
        result = discriminator(test_graph)
        
        print(f"Score shape: {result['score'].shape}")
        print(f"Score value: {result['score'].item():.4f}")
        
        physics_stats = result['physics_stats']
        print(f"Divergence L2 norm: {physics_stats['div_l2'].item():.6f}")
        print(f"Vorticity L2 norm: {physics_stats['vort_l2'].item():.6f}")
        print(f"NSE residual L2 norm: {physics_stats['nse_l2'].item():.6f}")
        print(f"Divergence mean: {physics_stats['div_mean'].item():.6f}")
        print(f"Vorticity mean: {physics_stats['vort_mean'].item():.6f}")
    
    # 测试批量处理
    test_graphs = [test_graph, test_graph]
    batch_result = discriminator.forward_batch(test_graphs)
    
    print(f"Batch scores shape: {batch_result['scores'].shape}")
    
    print("✓ Physics Discriminator test completed successfully!")