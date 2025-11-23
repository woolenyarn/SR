"""
Patch-Graph判别器实现

该模块实现了基于局部子图采样的Patch-Graph判别器，用于验证生成图的局部几何拓扑真实性。
主要功能包括：
1. 局部子图采样算法
2. 共享的小型GNN判别网络
3. 局部真实性判别逻辑
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.utils import k_hop_subgraph, to_dense_batch
from typing import List, Tuple, Optional, Dict
import numpy as np
import random


class PatchSampler:
    """局部子图采样器"""
    
    def __init__(self, patch_size: int = 32, num_patches: int = 8, hop: int = 2):
        """
        初始化采样器
        
        Args:
            patch_size: 每个patch的目标节点数
            num_patches: 每个图采样的patch数量
            hop: k-hop邻域大小
        """
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.hop = hop
    
    def sample_patches(self, graph: Data) -> List[Data]:
        """
        从图中采样多个局部子图patch
        
        Args:
            graph: 输入图数据
            
        Returns:
            采样的patch列表
        """
        patches = []
        num_nodes = graph.x.size(0)
        
        # 随机选择中心节点
        center_nodes = torch.randperm(num_nodes)[:self.num_patches]
        
        for center in center_nodes:
            # 提取k-hop子图
            subset, edge_index, mapping, edge_mask = k_hop_subgraph(
                node_idx=center.item(),
                num_hops=self.hop,
                edge_index=graph.edge_index,
                relabel_nodes=True,
                num_nodes=num_nodes
            )
            
            # 如果子图太大，进一步采样
            if len(subset) > self.patch_size:
                # 保留中心节点，随机采样其他节点
                center_idx = mapping.item()  # 重标记后的中心节点索引
                other_nodes = [i for i in range(len(subset)) if i != center_idx]
                selected_others = random.sample(other_nodes, 
                                              min(self.patch_size - 1, len(other_nodes)))
                selected_nodes = [center_idx] + selected_others
                
                # 重新构建子图
                node_mask = torch.zeros(len(subset), dtype=torch.bool)
                node_mask[selected_nodes] = True
                
                # 更新节点特征和坐标
                patch_x = graph.x[subset][node_mask]
                if hasattr(graph, 'pos') and graph.pos is not None:
                    patch_pos = graph.pos[subset][node_mask]
                else:
                    patch_pos = None
                
                # 更新边
                edge_mask_new = node_mask[edge_index[0]] & node_mask[edge_index[1]]
                patch_edge_index = edge_index[:, edge_mask_new]
                
                # 重新映射节点索引
                node_mapping = torch.zeros(len(subset), dtype=torch.long) - 1
                node_mapping[node_mask] = torch.arange(node_mask.sum())
                patch_edge_index = node_mapping[patch_edge_index]
                
            else:
                patch_x = graph.x[subset]
                patch_edge_index = edge_index
                if hasattr(graph, 'pos') and graph.pos is not None:
                    patch_pos = graph.pos[subset]
                else:
                    patch_pos = None
            
            # 创建patch数据
            patch = Data(
                x=patch_x,
                edge_index=patch_edge_index,
                pos=patch_pos
            )
            patches.append(patch)
        
        return patches
    
    def sample_patches_batch(self, graphs: List[Data]) -> List[List[Data]]:
        """
        批量采样patches
        
        Args:
            graphs: 图数据列表
            
        Returns:
            每个图对应的patches列表
        """
        all_patches = []
        for graph in graphs:
            patches = self.sample_patches(graph)
            all_patches.append(patches)
        return all_patches


class PatchGNN(nn.Module):
    """用于patch判别的小型GNN网络"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 3, 
                 dropout: float = 0.1):
        """
        初始化Patch GNN
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: GNN层数
            dropout: dropout概率
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        # GNN层
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # 第一层
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # 中间层
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # 最后一层
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # 全局池化后的分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # mean + max pooling
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, F]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]
            
        Returns:
            patch真实性得分 [B, 1]
        """
        # GNN特征提取
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            # 只有在有足够样本时才使用BatchNorm
            if x.size(0) > 1:
                x = bn(x)
            if i < len(self.convs) - 1:  # 最后一层不加激活
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # 全局池化
        if batch is None:
            # 单个图的情况
            mean_pool = torch.mean(x, dim=0, keepdim=True)
            max_pool = torch.max(x, dim=0, keepdim=True)[0]
        else:
            # 批次图的情况
            mean_pool = global_mean_pool(x, batch)
            max_pool = global_max_pool(x, batch)
        
        # 拼接池化特征
        graph_repr = torch.cat([mean_pool, max_pool], dim=-1)
        
        # 分类
        score = self.classifier(graph_repr)
        
        return score


class PatchGraphDiscriminator(nn.Module):
    """Patch-Graph判别器主类"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 3,
                 patch_size: int = 32, num_patches: int = 8, hop: int = 2,
                 dropout: float = 0.1):
        """
        初始化Patch-Graph判别器
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: GNN层数
            patch_size: patch大小
            num_patches: patch数量
            hop: k-hop邻域
            dropout: dropout概率
        """
        super().__init__()
        
        self.patch_sampler = PatchSampler(patch_size, num_patches, hop)
        self.patch_gnn = PatchGNN(input_dim, hidden_dim, num_layers, dropout)
        
        # 用于聚合多个patch得分的网络
        self.score_aggregator = nn.Sequential(
            nn.Linear(num_patches, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.num_patches = num_patches
    
    def forward(self, graph: Data) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            graph: 输入图数据
            
        Returns:
            包含patch得分和最终得分的字典
        """
        # 采样patches
        patches = self.patch_sampler.sample_patches(graph)
        
        # 对每个patch进行判别
        patch_scores = []
        for patch in patches:
            score = self.patch_gnn(patch.x, patch.edge_index)
            patch_scores.append(score)
        
        # 聚合patch得分
        if len(patch_scores) < self.num_patches:
            # 如果patch数量不足，用零填充
            while len(patch_scores) < self.num_patches:
                patch_scores.append(torch.zeros_like(patch_scores[0]))
        
        # 将所有patch得分拼接成一个向量
        patch_scores_tensor = torch.cat(patch_scores, dim=0).view(1, -1)  # [1, num_patches]
        final_score = self.score_aggregator(patch_scores_tensor)
        
        return {
            'patch_scores': patch_scores_tensor,
            'final_score': final_score,
            'individual_scores': patch_scores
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
        final_scores = torch.cat([r['final_score'] for r in batch_results], dim=0)
        patch_scores = torch.cat([r['patch_scores'] for r in batch_results], dim=0)
        
        return {
            'final_scores': final_scores,
            'patch_scores': patch_scores,
            'individual_results': batch_results
        }


def create_patch_discriminator(input_dim: int, **kwargs) -> PatchGraphDiscriminator:
    """
    工厂函数：创建Patch-Graph判别器
    
    Args:
        input_dim: 输入特征维度
        **kwargs: 其他参数
        
    Returns:
        PatchGraphDiscriminator实例
    """
    return PatchGraphDiscriminator(input_dim, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("Testing Patch-Graph Discriminator...")
    
    # 创建测试数据
    num_nodes = 200
    input_dim = 4
    
    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 3))
    pos = torch.randn(num_nodes, 3)
    
    test_graph = Data(x=x, edge_index=edge_index, pos=pos)
    
    # 创建判别器
    discriminator = create_patch_discriminator(
        input_dim=input_dim,
        hidden_dim=64,
        num_layers=3,
        patch_size=32,
        num_patches=8,
        hop=2
    )
    
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # 测试前向传播
    with torch.no_grad():
        result = discriminator(test_graph)
        
        print(f"Final score shape: {result['final_score'].shape}")
        print(f"Patch scores shape: {result['patch_scores'].shape}")
        print(f"Number of individual scores: {len(result['individual_scores'])}")
        print(f"Final score value: {result['final_score'].item():.4f}")
    
    # 测试批量处理
    test_graphs = [test_graph, test_graph]
    batch_result = discriminator.forward_batch(test_graphs)
    
    print(f"Batch final scores shape: {batch_result['final_scores'].shape}")
    print(f"Batch patch scores shape: {batch_result['patch_scores'].shape}")
    
    print("✓ Patch-Graph Discriminator test completed successfully!")