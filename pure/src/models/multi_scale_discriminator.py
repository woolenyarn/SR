"""
多尺度判别器网络实现

该模块实现了整合三个子判别器的MultiScaleDiscriminator网络，包括：
1. 整合三个子判别器
2. 条件GAN框架实现
3. WGAN-GP损失计算
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from typing import List, Tuple, Optional, Dict, Union
import numpy as np

try:
    from .patch_discriminator import PatchGraphDiscriminator, create_patch_discriminator
    from .spectral_discriminator import SpectralDiscriminator, create_spectral_discriminator
    from .physics_discriminator import PhysicsDiscriminator, create_physics_discriminator
except ImportError:
    # 用于直接运行测试
    from patch_discriminator import PatchGraphDiscriminator, create_patch_discriminator
    from spectral_discriminator import SpectralDiscriminator, create_spectral_discriminator
    from physics_discriminator import PhysicsDiscriminator, create_physics_discriminator


class MultiScaleDiscriminator(nn.Module):
    """多尺度判别器主类"""
    
    def __init__(self, input_dim: int, 
                 patch_config: Optional[Dict] = None,
                 spectral_config: Optional[Dict] = None,
                 physics_config: Optional[Dict] = None,
                 fusion_hidden_dim: int = 256,
                 dropout: float = 0.1):
        """
        初始化多尺度判别器
        
        Args:
            input_dim: 输入特征维度
            patch_config: Patch判别器配置
            spectral_config: Spectral判别器配置
            physics_config: Physics判别器配置
            fusion_hidden_dim: 融合网络隐藏层维度
            dropout: dropout概率
        """
        super().__init__()
        
        self.input_dim = input_dim
        
        # 默认配置
        if patch_config is None:
            patch_config = {
                'hidden_dim': 64,
                'num_layers': 3,
                'patch_size': 32,
                'num_patches': 8,
                'hop': 2,
                'dropout': dropout
            }
        
        if spectral_config is None:
            spectral_config = {
                'hidden_dim': 128,
                'num_layers': 3,
                'cheb_K': 3,
                'max_eigenvals': 50,
                'num_filters': 10,
                'dropout': dropout
            }
        
        if physics_config is None:
            physics_config = {
                'hidden_dim': 128,
                'num_layers': 3,
                'viscosity': 1e-3,
                'density': 1.0,
                'dropout': dropout
            }
        
        # 创建子判别器
        self.patch_discriminator = create_patch_discriminator(input_dim, **patch_config)
        self.spectral_discriminator = create_spectral_discriminator(input_dim, **spectral_config)
        self.physics_discriminator = create_physics_discriminator(input_dim, **physics_config)
        
        # 特征融合网络
        # 每个判别器输出1个得分，总共3个得分
        self.score_fusion = nn.Sequential(
            nn.Linear(3, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, 1)
        )
        
        # 权重学习网络（用于自适应权重）
        self.weight_net = nn.Sequential(
            nn.Linear(3, fusion_hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(fusion_hidden_dim // 4, 3),
            nn.Softmax(dim=-1)
        )
        
        # 条件判别器（用于条件GAN）
        self.conditional_processor = nn.Sequential(
            nn.Linear(input_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, fusion_hidden_dim // 4),
            nn.ReLU()
        )
        
        # 最终条件判别网络
        self.final_discriminator = nn.Sequential(
            nn.Linear(1 + fusion_hidden_dim // 4, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, 1)
        )
        
        self.dropout = dropout
    
    def forward(self, hr_graph: Data, lr_graph: Optional[Data] = None, 
                return_individual: bool = False) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            hr_graph: 高分辨率图数据
            lr_graph: 低分辨率图数据（用于条件判别）
            return_individual: 是否返回各个子判别器的结果
            
        Returns:
            判别结果字典
        """
        # 各个子判别器的判别
        patch_result = self.patch_discriminator(hr_graph)
        spectral_result = self.spectral_discriminator(hr_graph)
        physics_result = self.physics_discriminator(hr_graph)
        
        # 提取得分
        patch_score = patch_result['final_score']
        spectral_score = spectral_result['score']
        physics_score = physics_result['score']
        
        # 拼接得分
        all_scores = torch.cat([patch_score, spectral_score, physics_score], dim=-1)
        
        # 学习自适应权重
        weights = self.weight_net(all_scores)
        
        # 加权融合得分
        weighted_score = torch.sum(all_scores * weights, dim=-1, keepdim=True)
        
        # 通过融合网络
        fused_score = self.score_fusion(all_scores)
        
        # 条件判别（如果提供了低分辨率图）
        if lr_graph is not None:
            # 处理条件信息
            lr_condition = torch.mean(lr_graph.x, dim=0)  # 全局平均作为条件
            condition_feat = self.conditional_processor(lr_condition)
            
            # 融合条件信息和判别得分
            conditional_input = torch.cat([fused_score, condition_feat.unsqueeze(0)], dim=-1)
            final_score = self.final_discriminator(conditional_input)
        else:
            final_score = fused_score
        
        result = {
            'final_score': final_score,
            'fused_score': fused_score,
            'weighted_score': weighted_score,
            'weights': weights,
            'patch_score': patch_score,
            'spectral_score': spectral_score,
            'physics_score': physics_score
        }
        
        if return_individual:
            result.update({
                'patch_result': patch_result,
                'spectral_result': spectral_result,
                'physics_result': physics_result
            })
        
        return result
    
    def forward_batch(self, hr_graphs: List[Data], lr_graphs: Optional[List[Data]] = None,
                     return_individual: bool = False) -> Dict[str, torch.Tensor]:
        """
        批量前向传播
        
        Args:
            hr_graphs: 高分辨率图数据列表
            lr_graphs: 低分辨率图数据列表
            return_individual: 是否返回各个子判别器的结果
            
        Returns:
            批量判别结果字典
        """
        batch_results = []
        
        for i, hr_graph in enumerate(hr_graphs):
            lr_graph = lr_graphs[i] if lr_graphs is not None else None
            result = self.forward(hr_graph, lr_graph, return_individual)
            batch_results.append(result)
        
        # 聚合批量结果
        final_scores = torch.cat([r['final_score'] for r in batch_results], dim=0)
        fused_scores = torch.cat([r['fused_score'] for r in batch_results], dim=0)
        weighted_scores = torch.cat([r['weighted_score'] for r in batch_results], dim=0)
        weights = torch.cat([r['weights'] for r in batch_results], dim=0)
        
        batch_result = {
            'final_scores': final_scores,
            'fused_scores': fused_scores,
            'weighted_scores': weighted_scores,
            'weights': weights,
            'individual_results': batch_results
        }
        
        return batch_result


class WGANGPLoss:
    """WGAN-GP损失函数实现"""
    
    def __init__(self, lambda_gp: float = 10.0, device: torch.device = None):
        """
        初始化WGAN-GP损失
        
        Args:
            lambda_gp: 梯度惩罚权重
            device: 计算设备
        """
        self.lambda_gp = lambda_gp
        self.device = device if device is not None else torch.device('cpu')
    
    def compute_gradient_penalty(self, discriminator: MultiScaleDiscriminator,
                               real_graph: Data, fake_graph: Data,
                               lr_graph: Optional[Data] = None) -> torch.Tensor:
        """
        计算梯度惩罚项
        
        Args:
            discriminator: 判别器网络
            real_graph: 真实图数据
            fake_graph: 生成图数据
            lr_graph: 低分辨率条件图
            
        Returns:
            梯度惩罚值
        """
        batch_size = 1
        alpha = torch.rand(batch_size, 1, device=self.device)
        
        # 插值图数据
        interpolated_x = alpha * real_graph.x + (1 - alpha) * fake_graph.x
        interpolated_graph = Data(
            x=interpolated_x,
            edge_index=real_graph.edge_index,  # 使用真实图的边结构
            pos=real_graph.pos if hasattr(real_graph, 'pos') else None
        )
        
        interpolated_x.requires_grad_(True)
        
        # 计算判别器输出
        disc_interpolated = discriminator(interpolated_graph, lr_graph)['final_score']
        
        # 计算梯度
        gradients = torch.autograd.grad(
            outputs=disc_interpolated,
            inputs=interpolated_x,
            grad_outputs=torch.ones_like(disc_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # 计算梯度范数
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return gradient_penalty
    
    def discriminator_loss(self, discriminator: MultiScaleDiscriminator,
                          real_graph: Data, fake_graph: Data,
                          lr_graph: Optional[Data] = None) -> Dict[str, torch.Tensor]:
        """
        计算判别器损失
        
        Args:
            discriminator: 判别器网络
            real_graph: 真实图数据
            fake_graph: 生成图数据
            lr_graph: 低分辨率条件图
            
        Returns:
            损失字典
        """
        # 真实样本得分
        real_score = discriminator(real_graph, lr_graph)['final_score']
        
        # 生成样本得分
        fake_score = discriminator(fake_graph, lr_graph)['final_score']
        
        # WGAN损失
        wgan_loss = torch.mean(fake_score) - torch.mean(real_score)
        
        # 梯度惩罚
        gradient_penalty = self.compute_gradient_penalty(
            discriminator, real_graph, fake_graph, lr_graph
        )
        
        # 总损失
        total_loss = wgan_loss + self.lambda_gp * gradient_penalty
        
        return {
            'total_loss': total_loss,
            'wgan_loss': wgan_loss,
            'gradient_penalty': gradient_penalty,
            'real_score': torch.mean(real_score),
            'fake_score': torch.mean(fake_score)
        }
    
    def generator_loss(self, discriminator: MultiScaleDiscriminator,
                      fake_graph: Data, lr_graph: Optional[Data] = None) -> Dict[str, torch.Tensor]:
        """
        计算生成器损失
        
        Args:
            discriminator: 判别器网络
            fake_graph: 生成图数据
            lr_graph: 低分辨率条件图
            
        Returns:
            损失字典
        """
        # 生成样本得分
        fake_score = discriminator(fake_graph, lr_graph)['final_score']
        
        # 生成器损失（希望判别器认为生成样本是真实的）
        generator_loss = -torch.mean(fake_score)
        
        return {
            'generator_loss': generator_loss,
            'fake_score': torch.mean(fake_score)
        }


def create_multi_scale_discriminator(input_dim: int, **kwargs) -> MultiScaleDiscriminator:
    """
    工厂函数：创建多尺度判别器
    
    Args:
        input_dim: 输入特征维度
        **kwargs: 其他参数
        
    Returns:
        MultiScaleDiscriminator实例
    """
    return MultiScaleDiscriminator(input_dim, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("Testing Multi-Scale Discriminator...")
    
    # 创建测试数据
    num_nodes_hr = 200
    num_nodes_lr = 50
    input_dim = 4
    
    # 高分辨率图
    x_hr = torch.randn(num_nodes_hr, input_dim)
    edge_list_hr = []
    for i in range(num_nodes_hr - 1):
        edge_list_hr.append([i, i + 1])
        edge_list_hr.append([i + 1, i])
    for _ in range(num_nodes_hr):
        i, j = torch.randint(0, num_nodes_hr, (2,))
        if i != j:
            edge_list_hr.append([i.item(), j.item()])
    
    edge_index_hr = torch.tensor(edge_list_hr).T
    hr_graph = Data(x=x_hr, edge_index=edge_index_hr)
    
    # 低分辨率图
    x_lr = torch.randn(num_nodes_lr, input_dim)
    edge_list_lr = []
    for i in range(num_nodes_lr - 1):
        edge_list_lr.append([i, i + 1])
        edge_list_lr.append([i + 1, i])
    for _ in range(num_nodes_lr // 2):
        i, j = torch.randint(0, num_nodes_lr, (2,))
        if i != j:
            edge_list_lr.append([i.item(), j.item()])
    
    edge_index_lr = torch.tensor(edge_list_lr).T
    lr_graph = Data(x=x_lr, edge_index=edge_index_lr)
    
    # 创建多尺度判别器
    discriminator = create_multi_scale_discriminator(
        input_dim=input_dim,
        fusion_hidden_dim=256,
        dropout=0.1
    )
    
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # 测试前向传播
    with torch.no_grad():
        # 无条件判别
        result = discriminator(hr_graph, return_individual=True)
        
        print(f"Final score shape: {result['final_score'].shape}")
        print(f"Final score value: {result['final_score'].item():.4f}")
        print(f"Patch score: {result['patch_score'].item():.4f}")
        print(f"Spectral score: {result['spectral_score'].item():.4f}")
        print(f"Physics score: {result['physics_score'].item():.4f}")
        print(f"Weights: {result['weights'].squeeze().tolist()}")
        
        # 条件判别
        cond_result = discriminator(hr_graph, lr_graph)
        print(f"Conditional score: {cond_result['final_score'].item():.4f}")
    
    # 测试WGAN-GP损失
    wgan_gp = WGANGPLoss(lambda_gp=10.0)
    
    # 创建假图（模拟生成器输出）
    fake_graph = Data(x=torch.randn_like(hr_graph.x), edge_index=hr_graph.edge_index)
    
    # 测试判别器损失
    discriminator.train()
    disc_loss = wgan_gp.discriminator_loss(discriminator, hr_graph, fake_graph, lr_graph)
    
    print(f"Discriminator loss: {disc_loss['total_loss'].item():.4f}")
    print(f"WGAN loss: {disc_loss['wgan_loss'].item():.4f}")
    print(f"Gradient penalty: {disc_loss['gradient_penalty'].item():.4f}")
    
    # 测试生成器损失
    gen_loss = wgan_gp.generator_loss(discriminator, fake_graph, lr_graph)
    print(f"Generator loss: {gen_loss['generator_loss'].item():.4f}")
    
    # 测试批量处理
    hr_graphs = [hr_graph, hr_graph]
    lr_graphs = [lr_graph, lr_graph]
    batch_result = discriminator.forward_batch(hr_graphs, lr_graphs)
    
    print(f"Batch final scores shape: {batch_result['final_scores'].shape}")
    print(f"Batch weights shape: {batch_result['weights'].shape}")
    
    print("✓ Multi-Scale Discriminator test completed successfully!")