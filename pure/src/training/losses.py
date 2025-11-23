"""
复合损失函数实现

该模块实现了GNN-GAN训练所需的各种损失函数，包括：
1. GAN损失、物理损失、谱损失和特征匹配损失
2. 损失权重自适应调整机制
3. 完整的CompositeLoss类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, degree
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import math

try:
    from ..models.multi_scale_discriminator import MultiScaleDiscriminator
    from ..models.physics_discriminator import PhysicsCalculator
    from ..models.spectral_discriminator import SpectralFeatureExtractor
except ImportError:
    # 用于直接运行测试
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from models.multi_scale_discriminator import MultiScaleDiscriminator
    from models.physics_discriminator import PhysicsCalculator
    from models.spectral_discriminator import SpectralFeatureExtractor


class GANLoss(nn.Module):
    """GAN损失函数"""
    
    def __init__(self, loss_type: str = 'wgan-gp', lambda_gp: float = 10.0):
        """
        初始化GAN损失
        
        Args:
            loss_type: 损失类型 ('wgan-gp', 'lsgan', 'vanilla')
            lambda_gp: 梯度惩罚权重
        """
        super().__init__()
        self.loss_type = loss_type
        self.lambda_gp = lambda_gp
    
    def discriminator_loss(self, real_scores: torch.Tensor, 
                          fake_scores: torch.Tensor,
                          gradient_penalty: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        计算判别器损失
        
        Args:
            real_scores: 真实样本得分
            fake_scores: 生成样本得分
            gradient_penalty: 梯度惩罚项
            
        Returns:
            损失字典
        """
        if self.loss_type == 'wgan-gp':
            # WGAN损失
            wgan_loss = torch.mean(fake_scores) - torch.mean(real_scores)
            
            # 总损失
            if gradient_penalty is not None:
                total_loss = wgan_loss + self.lambda_gp * gradient_penalty
            else:
                total_loss = wgan_loss
            
            return {
                'total_loss': total_loss,
                'wgan_loss': wgan_loss,
                'gradient_penalty': gradient_penalty if gradient_penalty is not None else torch.tensor(0.0),
                'real_score_mean': torch.mean(real_scores),
                'fake_score_mean': torch.mean(fake_scores)
            }
        
        elif self.loss_type == 'lsgan':
            # LSGAN损失
            real_loss = torch.mean((real_scores - 1) ** 2)
            fake_loss = torch.mean(fake_scores ** 2)
            total_loss = 0.5 * (real_loss + fake_loss)
            
            return {
                'total_loss': total_loss,
                'real_loss': real_loss,
                'fake_loss': fake_loss
            }
        
        elif self.loss_type == 'vanilla':
            # 标准GAN损失
            real_loss = F.binary_cross_entropy_with_logits(real_scores, torch.ones_like(real_scores))
            fake_loss = F.binary_cross_entropy_with_logits(fake_scores, torch.zeros_like(fake_scores))
            total_loss = real_loss + fake_loss
            
            return {
                'total_loss': total_loss,
                'real_loss': real_loss,
                'fake_loss': fake_loss
            }
        
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
    
    def generator_loss(self, fake_scores: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算生成器损失
        
        Args:
            fake_scores: 生成样本得分
            
        Returns:
            损失字典
        """
        if self.loss_type == 'wgan-gp':
            # WGAN生成器损失
            gen_loss = -torch.mean(fake_scores)
            
        elif self.loss_type == 'lsgan':
            # LSGAN生成器损失
            gen_loss = 0.5 * torch.mean((fake_scores - 1) ** 2)
            
        elif self.loss_type == 'vanilla':
            # 标准GAN生成器损失
            gen_loss = F.binary_cross_entropy_with_logits(fake_scores, torch.ones_like(fake_scores))
            
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return {
            'generator_loss': gen_loss,
            'fake_score_mean': torch.mean(fake_scores)
        }


class PhysicsLoss(nn.Module):
    """物理约束损失函数"""
    
    def __init__(self, viscosity: float = 1e-3, density: float = 1.0):
        """
        初始化物理损失
        
        Args:
            viscosity: 动力粘度
            density: 流体密度
        """
        super().__init__()
        self.physics_calculator = PhysicsCalculator(viscosity, density)
    
    def forward(self, fake_graph: Data, real_graph: Optional[Data] = None) -> Dict[str, torch.Tensor]:
        """
        计算物理损失
        
        Args:
            fake_graph: 生成的图数据
            real_graph: 真实图数据（可选，用于对比）
            
        Returns:
            物理损失字典
        """
        # 计算生成图的物理统计量
        fake_stats = self.physics_calculator.compute_physics_statistics(fake_graph)
        
        # 散度损失（不可压缩流体应该散度为0）
        divergence_loss = fake_stats['div_l2']
        
        # NSE残差损失
        nse_loss = fake_stats['nse_l2']
        
        # 涡量合理性损失（涡量不应过大）
        vorticity_loss = torch.clamp(fake_stats['vort_l2'] - 1.0, min=0.0)  # 允许适度涡量
        
        # 如果有真实图，计算相对损失
        if real_graph is not None:
            real_stats = self.physics_calculator.compute_physics_statistics(real_graph)
            
            # 相对散度误差
            div_relative_loss = F.mse_loss(fake_stats['div_mean'], real_stats['div_mean'])
            
            # 相对涡量误差
            vort_relative_loss = F.mse_loss(fake_stats['vort_mean'], real_stats['vort_mean'])
            
            # 相对NSE残差误差
            nse_relative_loss = F.mse_loss(fake_stats['nse_mean'], real_stats['nse_mean'])
            
        else:
            div_relative_loss = torch.tensor(0.0)
            vort_relative_loss = torch.tensor(0.0)
            nse_relative_loss = torch.tensor(0.0)
        
        # 总物理损失
        total_physics_loss = (divergence_loss + 
                             0.1 * nse_loss + 
                             0.05 * vorticity_loss +
                             div_relative_loss +
                             0.1 * vort_relative_loss +
                             0.1 * nse_relative_loss)
        
        return {
            'total_physics_loss': total_physics_loss,
            'divergence_loss': divergence_loss,
            'nse_loss': nse_loss,
            'vorticity_loss': vorticity_loss,
            'div_relative_loss': div_relative_loss,
            'vort_relative_loss': vort_relative_loss,
            'nse_relative_loss': nse_relative_loss
        }


class SpectralLoss(nn.Module):
    """谱域损失函数"""
    
    def __init__(self, max_eigenvals: int = 50, num_filters: int = 10):
        """
        初始化谱损失
        
        Args:
            max_eigenvals: 最大特征值数量
            num_filters: 滤波器数量
        """
        super().__init__()
        self.spectral_extractor = SpectralFeatureExtractor(max_eigenvals, num_filters)
    
    def forward(self, fake_graph: Data, real_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算谱损失
        
        Args:
            fake_graph: 生成的图数据
            real_graph: 真实图数据
            
        Returns:
            谱损失字典
        """
        # 提取谱特征
        fake_spectral = self.spectral_extractor.extract_spectral_features(fake_graph)
        real_spectral = self.spectral_extractor.extract_spectral_features(real_graph)
        
        # 谱密度损失
        spectral_density_loss = F.mse_loss(
            fake_spectral['spectral_density'], 
            real_spectral['spectral_density']
        )
        
        # 滤波器响应损失
        filter_response_loss = F.mse_loss(
            fake_spectral['filter_responses'], 
            real_spectral['filter_responses']
        )
        
        # 谱能量损失
        spectral_energy_loss = F.mse_loss(
            fake_spectral['spectral_energy'].unsqueeze(0), 
            real_spectral['spectral_energy'].unsqueeze(0)
        )
        
        # 谱间隙损失
        spectral_gap_loss = F.mse_loss(
            fake_spectral['spectral_gap'].unsqueeze(0), 
            real_spectral['spectral_gap'].unsqueeze(0)
        )
        
        # 特征值分布损失（如果都有特征值）
        if (fake_spectral['eigenvals'].numel() > 0 and 
            real_spectral['eigenvals'].numel() > 0):
            # 取较小的长度
            min_len = min(fake_spectral['eigenvals'].size(0), 
                         real_spectral['eigenvals'].size(0))
            eigenval_loss = F.mse_loss(
                fake_spectral['eigenvals'][:min_len],
                real_spectral['eigenvals'][:min_len]
            )
        else:
            eigenval_loss = torch.tensor(0.0)
        
        # 总谱损失
        total_spectral_loss = (spectral_density_loss + 
                              filter_response_loss + 
                              0.1 * spectral_energy_loss +
                              0.1 * spectral_gap_loss +
                              0.05 * eigenval_loss)
        
        return {
            'total_spectral_loss': total_spectral_loss,
            'spectral_density_loss': spectral_density_loss,
            'filter_response_loss': filter_response_loss,
            'spectral_energy_loss': spectral_energy_loss,
            'spectral_gap_loss': spectral_gap_loss,
            'eigenval_loss': eigenval_loss
        }


class FeatureMatchingLoss(nn.Module):
    """特征匹配损失函数"""
    
    def __init__(self):
        """初始化特征匹配损失"""
        super().__init__()
    
    def forward(self, fake_features: Dict[str, torch.Tensor], 
                real_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        计算特征匹配损失
        
        Args:
            fake_features: 生成样本的判别器特征
            real_features: 真实样本的判别器特征
            
        Returns:
            特征匹配损失字典
        """
        total_fm_loss = torch.tensor(0.0)
        individual_losses = {}
        
        # 对每个特征层计算L2损失
        for key in fake_features.keys():
            if key in real_features:
                fake_feat = fake_features[key]
                real_feat = real_features[key]
                
                # 确保维度匹配
                if fake_feat.shape == real_feat.shape:
                    fm_loss = F.mse_loss(fake_feat, real_feat)
                    total_fm_loss += fm_loss
                    individual_losses[f'fm_loss_{key}'] = fm_loss
        
        return {
            'total_fm_loss': total_fm_loss,
            **individual_losses
        }


class AdaptiveWeightScheduler:
    """自适应权重调度器"""
    
    def __init__(self, initial_weights: Dict[str, float], 
                 adaptation_rate: float = 0.01,
                 min_weight: float = 0.001,
                 max_weight: float = 10.0):
        """
        初始化权重调度器
        
        Args:
            initial_weights: 初始权重字典
            adaptation_rate: 适应率
            min_weight: 最小权重
            max_weight: 最大权重
        """
        self.weights = initial_weights.copy()
        self.adaptation_rate = adaptation_rate
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.loss_history = {key: [] for key in initial_weights.keys()}
    
    def update_weights(self, loss_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        根据损失历史更新权重
        
        Args:
            loss_dict: 当前损失字典
            
        Returns:
            更新后的权重字典
        """
        # 记录损失历史
        for key, loss in loss_dict.items():
            if key in self.loss_history:
                self.loss_history[key].append(loss.item())
                # 只保留最近100步的历史
                if len(self.loss_history[key]) > 100:
                    self.loss_history[key] = self.loss_history[key][-100:]
        
        # 计算损失变化趋势
        for key in self.weights.keys():
            if len(self.loss_history[key]) >= 10:
                recent_losses = self.loss_history[key][-10:]
                early_losses = self.loss_history[key][-20:-10] if len(self.loss_history[key]) >= 20 else recent_losses
                
                recent_mean = np.mean(recent_losses)
                early_mean = np.mean(early_losses)
                
                # 如果损失增加，增加权重；如果损失减少，减少权重
                if recent_mean > early_mean * 1.1:  # 损失增加超过10%
                    self.weights[key] *= (1 + self.adaptation_rate)
                elif recent_mean < early_mean * 0.9:  # 损失减少超过10%
                    self.weights[key] *= (1 - self.adaptation_rate)
                
                # 限制权重范围
                self.weights[key] = np.clip(self.weights[key], self.min_weight, self.max_weight)
        
        return self.weights.copy()


class CompositeLoss(nn.Module):
    """复合损失函数主类"""
    
    def __init__(self, 
                 gan_loss_type: str = 'wgan-gp',
                 lambda_gp: float = 10.0,
                 initial_weights: Optional[Dict[str, float]] = None,
                 adaptive_weights: bool = True,
                 viscosity: float = 1e-3,
                 density: float = 1.0):
        """
        初始化复合损失函数
        
        Args:
            gan_loss_type: GAN损失类型
            lambda_gp: 梯度惩罚权重
            initial_weights: 初始损失权重
            adaptive_weights: 是否使用自适应权重
            viscosity: 动力粘度
            density: 流体密度
        """
        super().__init__()
        
        # 默认权重
        if initial_weights is None:
            initial_weights = {
                'gan': 0.01,
                'physics': 1.0,
                'spectral': 0.1,
                'feature_matching': 10.0,
                'reconstruction': 1.0
            }
        
        # 各个损失函数
        self.gan_loss = GANLoss(gan_loss_type, lambda_gp)
        self.physics_loss = PhysicsLoss(viscosity, density)
        self.spectral_loss = SpectralLoss()
        self.feature_matching_loss = FeatureMatchingLoss()
        
        # 重构损失（L2）
        self.reconstruction_loss = nn.MSELoss()
        
        # 权重管理
        self.adaptive_weights = adaptive_weights
        if adaptive_weights:
            self.weight_scheduler = AdaptiveWeightScheduler(initial_weights)
            self.current_weights = initial_weights.copy()
        else:
            self.current_weights = initial_weights
    
    def generator_loss(self, fake_graph: Data, real_graph: Data,
                      fake_disc_output: Dict[str, torch.Tensor],
                      real_disc_output: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        计算生成器总损失
        
        Args:
            fake_graph: 生成的图数据
            real_graph: 真实图数据
            fake_disc_output: 生成样本的判别器输出
            real_disc_output: 真实样本的判别器输出（用于特征匹配）
            
        Returns:
            生成器损失字典
        """
        losses = {}
        
        # GAN损失
        gan_losses = self.gan_loss.generator_loss(fake_disc_output['final_score'])
        losses.update({f'gen_{k}': v for k, v in gan_losses.items()})
        
        # 物理损失
        physics_losses = self.physics_loss(fake_graph, real_graph)
        losses.update(physics_losses)
        
        # 谱损失
        spectral_losses = self.spectral_loss(fake_graph, real_graph)
        losses.update(spectral_losses)
        
        # 重构损失
        recon_loss = self.reconstruction_loss(fake_graph.x, real_graph.x)
        losses['reconstruction_loss'] = recon_loss
        
        # 特征匹配损失
        if real_disc_output is not None:
            fm_losses = self.feature_matching_loss(fake_disc_output, real_disc_output)
            losses.update(fm_losses)
        else:
            losses['total_fm_loss'] = torch.tensor(0.0)
        
        # 更新权重（如果使用自适应权重）
        if self.adaptive_weights:
            loss_for_adaptation = {
                'gan': losses['gen_generator_loss'],
                'physics': losses['total_physics_loss'],
                'spectral': losses['total_spectral_loss'],
                'feature_matching': losses['total_fm_loss'],
                'reconstruction': losses['reconstruction_loss']
            }
            self.current_weights = self.weight_scheduler.update_weights(loss_for_adaptation)
        
        # 计算总损失
        total_loss = (
            self.current_weights['gan'] * losses['gen_generator_loss'] +
            self.current_weights['physics'] * losses['total_physics_loss'] +
            self.current_weights['spectral'] * losses['total_spectral_loss'] +
            self.current_weights['feature_matching'] * losses['total_fm_loss'] +
            self.current_weights['reconstruction'] * losses['reconstruction_loss']
        )
        
        losses['total_generator_loss'] = total_loss
        losses['current_weights'] = self.current_weights
        
        return losses
    
    def discriminator_loss(self, real_graph: Data, fake_graph: Data,
                          real_disc_output: Dict[str, torch.Tensor],
                          fake_disc_output: Dict[str, torch.Tensor],
                          gradient_penalty: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        计算判别器损失
        
        Args:
            real_graph: 真实图数据
            fake_graph: 生成图数据
            real_disc_output: 真实样本判别器输出
            fake_disc_output: 生成样本判别器输出
            gradient_penalty: 梯度惩罚项
            
        Returns:
            判别器损失字典
        """
        # GAN损失
        disc_losses = self.gan_loss.discriminator_loss(
            real_disc_output['final_score'],
            fake_disc_output['final_score'],
            gradient_penalty
        )
        
        return disc_losses


if __name__ == "__main__":
    # 测试代码
    print("Testing Composite Loss Functions...")
    
    # 创建测试数据
    num_nodes = 100
    input_dim = 4
    
    # 真实图
    x_real = torch.randn(num_nodes, input_dim)
    edge_list = []
    for i in range(num_nodes - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])
    
    edge_index = torch.tensor(edge_list).T
    real_graph = Data(x=x_real, edge_index=edge_index)
    
    # 生成图
    x_fake = torch.randn(num_nodes, input_dim)
    fake_graph = Data(x=x_fake, edge_index=edge_index)
    
    # 模拟判别器输出
    fake_disc_output = {
        'final_score': torch.randn(1, 1),
        'patch_score': torch.randn(1, 1),
        'spectral_score': torch.randn(1, 1),
        'physics_score': torch.randn(1, 1)
    }
    
    real_disc_output = {
        'final_score': torch.randn(1, 1),
        'patch_score': torch.randn(1, 1),
        'spectral_score': torch.randn(1, 1),
        'physics_score': torch.randn(1, 1)
    }
    
    # 创建复合损失
    composite_loss = CompositeLoss(adaptive_weights=True)
    
    print(f"Composite loss parameters: {sum(p.numel() for p in composite_loss.parameters()):,}")
    
    # 测试生成器损失
    gen_losses = composite_loss.generator_loss(
        fake_graph, real_graph, fake_disc_output, real_disc_output
    )
    
    print(f"Generator total loss: {gen_losses['total_generator_loss'].item():.4f}")
    print(f"GAN loss: {gen_losses['gen_generator_loss'].item():.4f}")
    print(f"Physics loss: {gen_losses['total_physics_loss'].item():.4f}")
    print(f"Spectral loss: {gen_losses['total_spectral_loss'].item():.4f}")
    print(f"Feature matching loss: {gen_losses['total_fm_loss'].item():.4f}")
    print(f"Reconstruction loss: {gen_losses['reconstruction_loss'].item():.4f}")
    
    # 测试判别器损失
    gradient_penalty = torch.tensor(1.0)
    disc_losses = composite_loss.discriminator_loss(
        real_graph, fake_graph, real_disc_output, fake_disc_output, gradient_penalty
    )
    
    print(f"Discriminator total loss: {disc_losses['total_loss'].item():.4f}")
    print(f"WGAN loss: {disc_losses['wgan_loss'].item():.4f}")
    print(f"Gradient penalty: {disc_losses['gradient_penalty'].item():.4f}")
    
    # 测试权重自适应
    print(f"Current weights: {gen_losses['current_weights']}")
    
    print("✓ Composite Loss Functions test completed successfully!")