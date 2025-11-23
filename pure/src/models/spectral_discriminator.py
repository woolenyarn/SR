"""
Spectral判别器实现

该模块实现了基于谱域特征的Spectral判别器，用于验证生成图的频谱分布真实性。
主要功能包括：
1. Chebyshev多项式谱特征提取
2. 多尺度滤波能量统计
3. 频域真实性判别网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import get_laplacian, to_dense_adj
from torch_geometric.nn import ChebConv
from typing import List, Tuple, Optional, Dict
import numpy as np
import math


class SpectralFeatureExtractor:
    """谱特征提取器"""
    
    def __init__(self, max_eigenvals: int = 50, num_filters: int = 10):
        """
        初始化谱特征提取器
        
        Args:
            max_eigenvals: 最大特征值数量
            num_filters: 滤波器数量
        """
        self.max_eigenvals = max_eigenvals
        self.num_filters = num_filters
    
    def compute_laplacian_eigendecomposition(self, edge_index: torch.Tensor, 
                                           num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算拉普拉斯矩阵的特征分解
        
        Args:
            edge_index: 边索引 [2, E]
            num_nodes: 节点数量
            
        Returns:
            特征值和特征向量
        """
        # 获取归一化拉普拉斯矩阵
        edge_index_lap, edge_weight = get_laplacian(
            edge_index, normalization='sym', num_nodes=num_nodes
        )
        
        # 转换为稠密矩阵
        L = to_dense_adj(edge_index_lap, edge_attr=edge_weight, max_num_nodes=num_nodes)[0]
        
        # 特征分解
        try:
            eigenvals, eigenvecs = torch.linalg.eigh(L)
            
            # 取前k个最小特征值（对应低频成分）
            k = min(self.max_eigenvals, eigenvals.size(0))
            eigenvals = eigenvals[:k]
            eigenvecs = eigenvecs[:, :k]
            
        except Exception as e:
            # 如果特征分解失败，使用零填充
            print(f"Warning: Eigendecomposition failed: {e}")
            eigenvals = torch.zeros(min(self.max_eigenvals, num_nodes))
            eigenvecs = torch.zeros(num_nodes, min(self.max_eigenvals, num_nodes))
        
        return eigenvals, eigenvecs
    
    def compute_spectral_density(self, eigenvals: torch.Tensor, 
                               num_bins: int = 20) -> torch.Tensor:
        """
        计算谱密度分布
        
        Args:
            eigenvals: 特征值
            num_bins: 直方图bins数量
            
        Returns:
            谱密度直方图
        """
        if eigenvals.numel() == 0:
            return torch.zeros(num_bins)
        
        # 计算直方图
        hist = torch.histc(eigenvals, bins=num_bins, min=0.0, max=2.0)
        
        # 归一化
        hist = hist / (hist.sum() + 1e-8)
        
        return hist
    
    def compute_filter_responses(self, x: torch.Tensor, eigenvals: torch.Tensor, 
                               eigenvecs: torch.Tensor) -> torch.Tensor:
        """
        计算多尺度滤波器响应
        
        Args:
            x: 节点特征 [N, F]
            eigenvals: 特征值 [K]
            eigenvecs: 特征向量 [N, K]
            
        Returns:
            滤波器响应 [num_filters, F]
        """
        if eigenvals.numel() == 0 or eigenvecs.numel() == 0:
            return torch.zeros(self.num_filters, x.size(1))
        
        responses = []
        
        # 定义不同尺度的滤波器
        for i in range(self.num_filters):
            # 高斯滤波器，不同的带宽
            sigma = 0.1 + i * 0.2
            filter_vals = torch.exp(-eigenvals / (2 * sigma**2))
            
            # 应用滤波器
            if eigenvecs.size(1) > 0:
                filtered_x = eigenvecs @ (filter_vals.unsqueeze(-1) * (eigenvecs.T @ x))
                response = torch.mean(filtered_x, dim=0)  # 全局平均
            else:
                response = torch.zeros(x.size(1))
            
            responses.append(response)
        
        return torch.stack(responses)
    
    def extract_spectral_features(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        提取完整的谱特征
        
        Args:
            graph: 输入图数据
            
        Returns:
            谱特征字典
        """
        num_nodes = graph.x.size(0)
        
        # 计算特征分解
        eigenvals, eigenvecs = self.compute_laplacian_eigendecomposition(
            graph.edge_index, num_nodes
        )
        
        # 计算谱密度
        spectral_density = self.compute_spectral_density(eigenvals)
        
        # 计算滤波器响应
        filter_responses = self.compute_filter_responses(graph.x, eigenvals, eigenvecs)
        
        # 计算谱能量统计
        spectral_energy = torch.sum(eigenvals)
        spectral_gap = eigenvals[1] - eigenvals[0] if eigenvals.numel() > 1 else torch.tensor(0.0)
        
        return {
            'eigenvals': eigenvals,
            'eigenvecs': eigenvecs,
            'spectral_density': spectral_density,
            'filter_responses': filter_responses,
            'spectral_energy': spectral_energy,
            'spectral_gap': spectral_gap
        }


class ChebyshevSpectralConv(nn.Module):
    """基于Chebyshev多项式的谱卷积层"""
    
    def __init__(self, in_channels: int, out_channels: int, K: int = 3):
        """
        初始化Chebyshev谱卷积层
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            K: Chebyshev多项式阶数
        """
        super().__init__()
        self.cheb_conv = ChebConv(in_channels, out_channels, K)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.cheb_conv(x, edge_index)


class SpectralDiscriminatorNet(nn.Module):
    """谱判别器网络"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 cheb_K: int = 3, num_filters: int = 10, dropout: float = 0.1):
        """
        初始化谱判别器网络
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: 网络层数
            cheb_K: Chebyshev多项式阶数
            num_filters: 滤波器数量
            dropout: dropout概率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_filters = num_filters
        
        # Chebyshev谱卷积层
        self.spectral_convs = nn.ModuleList()
        self.spectral_convs.append(ChebyshevSpectralConv(input_dim, hidden_dim, cheb_K))
        
        for _ in range(num_layers - 1):
            self.spectral_convs.append(ChebyshevSpectralConv(hidden_dim, hidden_dim, cheb_K))
        
        # 谱特征处理网络
        spectral_feature_dim = 20 + num_filters * input_dim + 2  # density + responses + energy + gap
        self.spectral_processor = nn.Sequential(
            nn.Linear(spectral_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 最终分类器
        final_dim = hidden_dim + hidden_dim // 2  # 节点特征 + 谱特征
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
                spectral_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, F]
            edge_index: 边索引 [2, E]
            spectral_features: 谱特征字典
            
        Returns:
            判别得分 [1]
        """
        # Chebyshev谱卷积
        h = x
        for conv in self.spectral_convs:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        
        # 全局池化节点特征
        node_repr = torch.mean(h, dim=0)  # [hidden_dim]
        
        # 处理谱特征
        spectral_feat_list = []
        
        # 谱密度
        spectral_feat_list.append(spectral_features['spectral_density'])
        
        # 滤波器响应（展平）
        filter_responses = spectral_features['filter_responses'].view(-1)
        spectral_feat_list.append(filter_responses)
        
        # 谱能量和谱间隙
        spectral_feat_list.append(spectral_features['spectral_energy'].unsqueeze(0))
        spectral_feat_list.append(spectral_features['spectral_gap'].unsqueeze(0))
        
        spectral_feat = torch.cat(spectral_feat_list)
        spectral_repr = self.spectral_processor(spectral_feat)
        
        # 融合特征
        combined_repr = torch.cat([node_repr, spectral_repr])
        
        # 分类
        score = self.classifier(combined_repr.unsqueeze(0))
        
        return score


class SpectralDiscriminator(nn.Module):
    """Spectral判别器主类"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3,
                 cheb_K: int = 3, max_eigenvals: int = 50, num_filters: int = 10,
                 dropout: float = 0.1):
        """
        初始化Spectral判别器
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: 网络层数
            cheb_K: Chebyshev多项式阶数
            max_eigenvals: 最大特征值数量
            num_filters: 滤波器数量
            dropout: dropout概率
        """
        super().__init__()
        
        self.feature_extractor = SpectralFeatureExtractor(max_eigenvals, num_filters)
        self.discriminator_net = SpectralDiscriminatorNet(
            input_dim, hidden_dim, num_layers, cheb_K, num_filters, dropout
        )
    
    def forward(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            graph: 输入图数据
            
        Returns:
            包含谱特征和判别得分的字典
        """
        # 提取谱特征
        spectral_features = self.feature_extractor.extract_spectral_features(graph)
        
        # 判别
        score = self.discriminator_net(graph.x, graph.edge_index, spectral_features)
        
        return {
            'score': score,
            'spectral_features': spectral_features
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


def create_spectral_discriminator(input_dim: int, **kwargs) -> SpectralDiscriminator:
    """
    工厂函数：创建Spectral判别器
    
    Args:
        input_dim: 输入特征维度
        **kwargs: 其他参数
        
    Returns:
        SpectralDiscriminator实例
    """
    return SpectralDiscriminator(input_dim, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("Testing Spectral Discriminator...")
    
    # 创建测试数据
    num_nodes = 100
    input_dim = 4
    
    x = torch.randn(num_nodes, input_dim)
    # 创建一个连通图
    edge_list = []
    for i in range(num_nodes - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])
    
    # 添加一些随机边
    for _ in range(num_nodes):
        i, j = torch.randint(0, num_nodes, (2,))
        if i != j:
            edge_list.append([i.item(), j.item()])
    
    edge_index = torch.tensor(edge_list).T
    
    test_graph = Data(x=x, edge_index=edge_index)
    
    # 创建判别器
    discriminator = create_spectral_discriminator(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=3,
        cheb_K=3,
        max_eigenvals=50,
        num_filters=10
    )
    
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # 测试前向传播
    with torch.no_grad():
        result = discriminator(test_graph)
        
        print(f"Score shape: {result['score'].shape}")
        print(f"Score value: {result['score'].item():.4f}")
        
        spectral_features = result['spectral_features']
        print(f"Eigenvalues shape: {spectral_features['eigenvals'].shape}")
        print(f"Spectral density shape: {spectral_features['spectral_density'].shape}")
        print(f"Filter responses shape: {spectral_features['filter_responses'].shape}")
        print(f"Spectral energy: {spectral_features['spectral_energy'].item():.4f}")
        print(f"Spectral gap: {spectral_features['spectral_gap'].item():.4f}")
    
    # 测试批量处理
    test_graphs = [test_graph, test_graph]
    batch_result = discriminator.forward_batch(test_graphs)
    
    print(f"Batch scores shape: {batch_result['scores'].shape}")
    
    print("✓ Spectral Discriminator test completed successfully!")