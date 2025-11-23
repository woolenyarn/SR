"""
判别器网络单元测试

测试所有判别器组件的功能正确性，包括：
1. 各判别器的输出格式
2. 物理约束计算的正确性
3. 判别器的收敛性
"""

import unittest
import torch
import torch.nn as nn
from torch_geometric.data import Data
import numpy as np
import sys
import os

# 添加src路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.patch_discriminator import PatchGraphDiscriminator, create_patch_discriminator
from models.spectral_discriminator import SpectralDiscriminator, create_spectral_discriminator
from models.physics_discriminator import PhysicsDiscriminator, create_physics_discriminator
from models.multi_scale_discriminator import MultiScaleDiscriminator, WGANGPLoss, create_multi_scale_discriminator


class TestPatchDiscriminator(unittest.TestCase):
    """Patch判别器测试"""
    
    def setUp(self):
        """设置测试数据"""
        self.input_dim = 4
        self.num_nodes = 100
        
        # 创建测试图
        x = torch.randn(self.num_nodes, self.input_dim)
        edge_list = []
        for i in range(self.num_nodes - 1):
            edge_list.append([i, i + 1])
            edge_list.append([i + 1, i])
        
        # 添加随机边
        for _ in range(self.num_nodes):
            i, j = torch.randint(0, self.num_nodes, (2,))
            if i != j:
                edge_list.append([i.item(), j.item()])
        
        edge_index = torch.tensor(edge_list).T
        self.test_graph = Data(x=x, edge_index=edge_index)
        
        # 创建判别器
        self.discriminator = create_patch_discriminator(
            input_dim=self.input_dim,
            hidden_dim=64,
            patch_size=32,
            num_patches=8
        )
    
    def test_output_format(self):
        """测试输出格式"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            
            # 检查输出键
            self.assertIn('final_score', result)
            self.assertIn('patch_scores', result)
            self.assertIn('individual_scores', result)
            
            # 检查输出形状
            self.assertEqual(result['final_score'].shape, torch.Size([1, 1]))
            self.assertEqual(result['patch_scores'].shape[1], 8)  # num_patches
            self.assertEqual(len(result['individual_scores']), 8)
    
    def test_batch_processing(self):
        """测试批量处理"""
        graphs = [self.test_graph, self.test_graph]
        
        with torch.no_grad():
            result = self.discriminator.forward_batch(graphs)
            
            self.assertEqual(result['final_scores'].shape, torch.Size([2, 1]))
            self.assertEqual(result['patch_scores'].shape, torch.Size([2, 8]))
    
    def test_gradient_flow(self):
        """测试梯度传播"""
        self.discriminator.train()
        result = self.discriminator(self.test_graph)
        loss = result['final_score'].mean()
        
        loss.backward()
        
        # 检查是否有梯度
        has_grad = False
        for param in self.discriminator.parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        
        self.assertTrue(has_grad, "No gradients found in discriminator")


class TestSpectralDiscriminator(unittest.TestCase):
    """Spectral判别器测试"""
    
    def setUp(self):
        """设置测试数据"""
        self.input_dim = 4
        self.num_nodes = 50  # 较小的图用于特征分解
        
        # 创建连通图
        x = torch.randn(self.num_nodes, self.input_dim)
        edge_list = []
        for i in range(self.num_nodes - 1):
            edge_list.append([i, i + 1])
            edge_list.append([i + 1, i])
        
        # 添加一些随机边确保连通性
        for _ in range(self.num_nodes // 2):
            i, j = torch.randint(0, self.num_nodes, (2,))
            if i != j:
                edge_list.append([i.item(), j.item()])
        
        edge_index = torch.tensor(edge_list).T
        self.test_graph = Data(x=x, edge_index=edge_index)
        
        # 创建判别器
        self.discriminator = create_spectral_discriminator(
            input_dim=self.input_dim,
            hidden_dim=64,
            max_eigenvals=20
        )
    
    def test_spectral_features(self):
        """测试谱特征提取"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            
            spectral_features = result['spectral_features']
            
            # 检查谱特征
            self.assertIn('eigenvals', spectral_features)
            self.assertIn('spectral_density', spectral_features)
            self.assertIn('filter_responses', spectral_features)
            self.assertIn('spectral_energy', spectral_features)
            self.assertIn('spectral_gap', spectral_features)
            
            # 检查形状
            self.assertTrue(spectral_features['eigenvals'].numel() > 0)
            self.assertEqual(spectral_features['spectral_density'].shape, torch.Size([20]))
            self.assertEqual(spectral_features['filter_responses'].shape[1], self.input_dim)
    
    def test_output_format(self):
        """测试输出格式"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            
            self.assertIn('score', result)
            self.assertEqual(result['score'].shape, torch.Size([1, 1]))
    
    def test_eigenvalue_properties(self):
        """测试特征值性质"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            eigenvals = result['spectral_features']['eigenvals']
            
            # 检查特征值是否有效（不是NaN或Inf）
            if eigenvals.numel() > 1:
                self.assertTrue(torch.all(torch.isfinite(eigenvals)))
                # 检查最小特征值接近0（拉普拉斯矩阵的性质）
                min_eigenval = torch.min(eigenvals)
                self.assertLess(abs(min_eigenval.item()), 1.0, "Minimum eigenvalue should be close to 0")
                # 检查特征值范围合理
                max_eigenval = torch.max(eigenvals)
                self.assertLess(max_eigenval.item(), 10.0, "Maximum eigenvalue should be reasonable")


class TestPhysicsDiscriminator(unittest.TestCase):
    """Physics判别器测试"""
    
    def setUp(self):
        """设置测试数据"""
        self.input_dim = 4  # [u, v, w, p]
        self.num_nodes = 80
        
        # 创建具有物理意义的测试数据
        x = torch.randn(self.num_nodes, self.input_dim) * 0.1
        x[:, :3] = x[:, :3] + torch.tensor([1.0, 0.0, 0.0])  # 主流方向
        
        # 创建连通图
        edge_list = []
        for i in range(self.num_nodes - 1):
            edge_list.append([i, i + 1])
            edge_list.append([i + 1, i])
        
        for _ in range(self.num_nodes // 2):
            i, j = torch.randint(0, self.num_nodes, (2,))
            if i != j:
                edge_list.append([i.item(), j.item()])
        
        edge_index = torch.tensor(edge_list).T
        self.test_graph = Data(x=x, edge_index=edge_index)
        
        # 创建判别器
        self.discriminator = create_physics_discriminator(
            input_dim=self.input_dim,
            hidden_dim=64,
            viscosity=1e-3,
            density=1.0
        )
    
    def test_physics_calculations(self):
        """测试物理量计算"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            physics_stats = result['physics_stats']
            
            # 检查物理统计量
            required_stats = [
                'div_mean', 'div_std', 'div_max', 'div_l2',
                'vort_mean', 'vort_std', 'vort_max', 'vort_l2',
                'nse_mean', 'nse_std', 'nse_max', 'nse_l2'
            ]
            
            for stat in required_stats:
                self.assertIn(stat, physics_stats)
                self.assertTrue(torch.isfinite(physics_stats[stat]))
    
    def test_conservation_properties(self):
        """测试守恒性质"""
        # 创建无散度场（理想情况）
        x_ideal = torch.zeros(self.num_nodes, self.input_dim)
        x_ideal[:, 0] = 1.0  # 均匀流
        
        ideal_graph = Data(x=x_ideal, edge_index=self.test_graph.edge_index)
        
        with torch.no_grad():
            result = self.discriminator(ideal_graph)
            physics_stats = result['physics_stats']
            
            # 理想情况下散度应该很小
            div_l2 = physics_stats['div_l2'].item()
            self.assertLess(div_l2, 1.0, "Divergence too large for uniform flow")
    
    def test_output_format(self):
        """测试输出格式"""
        with torch.no_grad():
            result = self.discriminator(self.test_graph)
            
            self.assertIn('score', result)
            self.assertIn('physics_stats', result)
            self.assertEqual(result['score'].shape, torch.Size([1, 1]))


class TestMultiScaleDiscriminator(unittest.TestCase):
    """多尺度判别器测试"""
    
    def setUp(self):
        """设置测试数据"""
        self.input_dim = 4
        self.num_nodes_hr = 100
        self.num_nodes_lr = 25
        
        # 高分辨率图
        x_hr = torch.randn(self.num_nodes_hr, self.input_dim)
        edge_list_hr = []
        for i in range(self.num_nodes_hr - 1):
            edge_list_hr.append([i, i + 1])
            edge_list_hr.append([i + 1, i])
        for _ in range(self.num_nodes_hr // 2):
            i, j = torch.randint(0, self.num_nodes_hr, (2,))
            if i != j:
                edge_list_hr.append([i.item(), j.item()])
        
        edge_index_hr = torch.tensor(edge_list_hr).T
        self.hr_graph = Data(x=x_hr, edge_index=edge_index_hr)
        
        # 低分辨率图
        x_lr = torch.randn(self.num_nodes_lr, self.input_dim)
        edge_list_lr = []
        for i in range(self.num_nodes_lr - 1):
            edge_list_lr.append([i, i + 1])
            edge_list_lr.append([i + 1, i])
        for _ in range(self.num_nodes_lr // 4):
            i, j = torch.randint(0, self.num_nodes_lr, (2,))
            if i != j:
                edge_list_lr.append([i.item(), j.item()])
        
        edge_index_lr = torch.tensor(edge_list_lr).T
        self.lr_graph = Data(x=x_lr, edge_index=edge_index_lr)
        
        # 创建多尺度判别器
        self.discriminator = create_multi_scale_discriminator(
            input_dim=self.input_dim,
            fusion_hidden_dim=128
        )
    
    def test_multi_scale_output(self):
        """测试多尺度输出"""
        with torch.no_grad():
            result = self.discriminator(self.hr_graph, return_individual=True)
            
            # 检查所有输出
            required_keys = [
                'final_score', 'fused_score', 'weighted_score', 'weights',
                'patch_score', 'spectral_score', 'physics_score'
            ]
            
            for key in required_keys:
                self.assertIn(key, result)
            
            # 检查权重归一化
            weights = result['weights'].squeeze()
            self.assertAlmostEqual(weights.sum().item(), 1.0, places=5)
            self.assertTrue(torch.all(weights >= 0))
    
    def test_conditional_discrimination(self):
        """测试条件判别"""
        with torch.no_grad():
            # 无条件
            result_uncond = self.discriminator(self.hr_graph)
            
            # 条件判别
            result_cond = self.discriminator(self.hr_graph, self.lr_graph)
            
            # 两种模式都应该有输出
            self.assertEqual(result_uncond['final_score'].shape, torch.Size([1, 1]))
            self.assertEqual(result_cond['final_score'].shape, torch.Size([1, 1]))
    
    def test_wgan_gp_loss(self):
        """测试WGAN-GP损失"""
        wgan_gp = WGANGPLoss(lambda_gp=10.0)
        
        # 创建假图
        fake_graph = Data(
            x=torch.randn_like(self.hr_graph.x),
            edge_index=self.hr_graph.edge_index
        )
        
        self.discriminator.train()
        
        # 测试判别器损失
        disc_loss = wgan_gp.discriminator_loss(
            self.discriminator, self.hr_graph, fake_graph, self.lr_graph
        )
        
        required_keys = ['total_loss', 'wgan_loss', 'gradient_penalty', 'real_score', 'fake_score']
        for key in required_keys:
            self.assertIn(key, disc_loss)
            self.assertTrue(torch.isfinite(disc_loss[key]))
        
        # 测试生成器损失
        gen_loss = wgan_gp.generator_loss(self.discriminator, fake_graph, self.lr_graph)
        
        self.assertIn('generator_loss', gen_loss)
        self.assertTrue(torch.isfinite(gen_loss['generator_loss']))
    
    def test_convergence_behavior(self):
        """测试收敛行为"""
        self.discriminator.train()
        optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=1e-4)
        
        # 创建真实和假数据
        real_graph = self.hr_graph
        fake_graph = Data(
            x=torch.randn_like(real_graph.x),
            edge_index=real_graph.edge_index
        )
        
        wgan_gp = WGANGPLoss(lambda_gp=10.0)
        
        initial_loss = None
        final_loss = None
        
        # 训练几步
        for i in range(5):
            optimizer.zero_grad()
            
            disc_loss = wgan_gp.discriminator_loss(
                self.discriminator, real_graph, fake_graph, self.lr_graph
            )
            
            loss = disc_loss['total_loss']
            
            if i == 0:
                initial_loss = loss.item()
            if i == 4:
                final_loss = loss.item()
            
            loss.backward()
            optimizer.step()
        
        # 损失应该是有限的
        self.assertTrue(np.isfinite(initial_loss))
        self.assertTrue(np.isfinite(final_loss))


class TestDiscriminatorIntegration(unittest.TestCase):
    """判别器集成测试"""
    
    def test_parameter_counts(self):
        """测试参数数量合理性"""
        input_dim = 4
        
        # 创建各个判别器
        patch_disc = create_patch_discriminator(input_dim, hidden_dim=64)
        spectral_disc = create_spectral_discriminator(input_dim, hidden_dim=64)
        physics_disc = create_physics_discriminator(input_dim, hidden_dim=64)
        multi_disc = create_multi_scale_discriminator(input_dim, fusion_hidden_dim=128)
        
        # 检查参数数量
        patch_params = sum(p.numel() for p in patch_disc.parameters())
        spectral_params = sum(p.numel() for p in spectral_disc.parameters())
        physics_params = sum(p.numel() for p in physics_disc.parameters())
        multi_params = sum(p.numel() for p in multi_disc.parameters())
        
        # 参数数量应该合理（不为0，不过大）
        self.assertGreater(patch_params, 1000)
        self.assertLess(patch_params, 1000000)
        
        self.assertGreater(spectral_params, 1000)
        self.assertLess(spectral_params, 1000000)
        
        self.assertGreater(physics_params, 1000)
        self.assertLess(physics_params, 1000000)
        
        # 多尺度判别器应该包含所有子判别器
        self.assertGreater(multi_params, max(patch_params, spectral_params, physics_params))
    
    def test_memory_efficiency(self):
        """测试内存效率"""
        input_dim = 4
        num_nodes = 200
        
        # 创建较大的测试图
        x = torch.randn(num_nodes, input_dim)
        edge_list = []
        for i in range(num_nodes - 1):
            edge_list.append([i, i + 1])
            edge_list.append([i + 1, i])
        
        edge_index = torch.tensor(edge_list).T
        test_graph = Data(x=x, edge_index=edge_index)
        
        # 创建判别器
        discriminator = create_multi_scale_discriminator(input_dim)
        
        # 测试前向传播不会出现内存错误
        try:
            with torch.no_grad():
                result = discriminator(test_graph)
                self.assertTrue(True)  # 如果到这里说明没有内存错误
        except RuntimeError as e:
            if "out of memory" in str(e):
                self.fail("Memory error during forward pass")
            else:
                raise e


if __name__ == '__main__':
    # 运行所有测试
    unittest.main(verbosity=2)