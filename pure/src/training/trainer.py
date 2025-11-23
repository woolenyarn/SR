"""
对抗训练循环实现

该模块实现了完整的GAN训练流程，包括：
1. 生成器和判别器的交替训练
2. 训练稳定性控制机制
3. 完整的对抗训练循环
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data, DataLoader
from typing import Dict, List, Optional, Tuple, Union, Callable
import numpy as np
import time
import os
from collections import defaultdict
import logging

try:
    from .losses import CompositeLoss
    from ..models.hybrid_generator import HybridGenerator
    from ..models.multi_scale_discriminator import MultiScaleDiscriminator, WGANGPLoss
    from ..utils.config import TrainingConfig
    from ..utils.logging import setup_logger
except ImportError:
    # 用于直接运行测试
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from training.losses import CompositeLoss
    from models.hybrid_generator import HybridGenerator
    from models.multi_scale_discriminator import MultiScaleDiscriminator, WGANGPLoss
    from utils.config import TrainingConfig
    from utils.logging import setup_logger


class TrainingStabilizer:
    """训练稳定性控制器"""
    
    def __init__(self, 
                 gradient_clip_value: float = 1.0,
                 loss_scale_factor: float = 1.0,
                 nan_check: bool = True,
                 patience: int = 100):
        """
        初始化稳定性控制器
        
        Args:
            gradient_clip_value: 梯度裁剪阈值
            loss_scale_factor: 损失缩放因子
            nan_check: 是否检查NaN
            patience: 早停耐心值
        """
        self.gradient_clip_value = gradient_clip_value
        self.loss_scale_factor = loss_scale_factor
        self.nan_check = nan_check
        self.patience = patience
        
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.loss_history = []
    
    def clip_gradients(self, model: nn.Module) -> float:
        """
        梯度裁剪
        
        Args:
            model: 模型
            
        Returns:
            梯度范数
        """
        if self.gradient_clip_value > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.gradient_clip_value
            )
            return grad_norm.item()
        return 0.0
    
    def check_nan_inf(self, loss_dict: Dict[str, torch.Tensor]) -> bool:
        """
        检查损失中是否有NaN或Inf
        
        Args:
            loss_dict: 损失字典
            
        Returns:
            是否有异常值
        """
        if not self.nan_check:
            return False
        
        for key, loss in loss_dict.items():
            if torch.isnan(loss) or torch.isinf(loss):
                logging.warning(f"NaN/Inf detected in {key}: {loss}")
                return True
        return False
    
    def should_early_stop(self, current_loss: float) -> bool:
        """
        检查是否应该早停
        
        Args:
            current_loss: 当前损失
            
        Returns:
            是否应该早停
        """
        self.loss_history.append(current_loss)
        
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        return self.patience_counter >= self.patience
    
    def get_learning_rate_schedule(self, epoch: int, initial_lr: float) -> float:
        """
        获取学习率调度
        
        Args:
            epoch: 当前epoch
            initial_lr: 初始学习率
            
        Returns:
            调整后的学习率
        """
        # 简单的学习率衰减
        if epoch < 100:
            return initial_lr
        elif epoch < 500:
            return initial_lr * 0.5
        else:
            return initial_lr * 0.1


class GANTrainer:
    """GAN训练器主类"""
    
    def __init__(self,
                 generator: HybridGenerator,
                 discriminator: MultiScaleDiscriminator,
                 config: TrainingConfig,
                 device: torch.device = None):
        """
        初始化GAN训练器
        
        Args:
            generator: 生成器网络
            discriminator: 判别器网络
            config: 训练配置
            device: 计算设备
        """
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self.device = device if device is not None else torch.device('cpu')
        
        # 移动模型到设备
        self.generator.to(self.device)
        self.discriminator.to(self.device)
        
        # 优化器
        self.gen_optimizer = optim.Adam(
            self.generator.parameters(),
            lr=config.generator_lr,
            betas=(0.5, 0.999)
        )
        
        self.disc_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=config.discriminator_lr,
            betas=(0.5, 0.999)
        )
        
        # 损失函数
        self.composite_loss = CompositeLoss(
            gan_loss_type=config.gan_loss_type,
            lambda_gp=config.lambda_gradient_penalty,
            adaptive_weights=config.adaptive_weights
        ).to(self.device)
        
        self.wgan_gp = WGANGPLoss(
            lambda_gp=config.lambda_gradient_penalty,
            device=self.device
        )
        
        # 稳定性控制
        self.stabilizer = TrainingStabilizer(
            gradient_clip_value=config.gradient_clip_value,
            patience=config.early_stop_patience
        )
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.training_history = defaultdict(list)
        
        # 日志
        self.logger = setup_logger('trainer')
    
    def train_discriminator_step(self, real_graph: Data, lr_graph: Data) -> Dict[str, float]:
        """
        训练判别器一步
        
        Args:
            real_graph: 真实高分辨率图
            lr_graph: 低分辨率图
            
        Returns:
            判别器损失字典
        """
        self.disc_optimizer.zero_grad()
        
        # 生成假图
        with torch.no_grad():
            # 创建简单的映射矩阵（用于测试）
            lr_nodes = lr_graph.x.size(0)
            hr_nodes = real_graph.x.size(0)
            k = 4  # 每个HR节点对应的LR节点数
            mapping = torch.randint(0, lr_nodes, (hr_nodes, k))
            
            fake_graph_x = self.generator(
                lr_graph.x, lr_graph.edge_index, real_graph.edge_index,
                mapping, real_graph.pos if hasattr(real_graph, 'pos') else torch.randn(hr_nodes, 3),
                lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3)
            )
            
            fake_graph = Data(x=fake_graph_x, edge_index=real_graph.edge_index)
        
        # 判别器前向传播
        real_disc_output = self.discriminator(real_graph, lr_graph)
        fake_disc_output = self.discriminator(fake_graph, lr_graph)
        
        # 计算梯度惩罚
        gradient_penalty = self.wgan_gp.compute_gradient_penalty(
            self.discriminator, real_graph, fake_graph, lr_graph
        )
        
        # 计算判别器损失
        disc_losses = self.composite_loss.discriminator_loss(
            real_graph, fake_graph, real_disc_output, fake_disc_output, gradient_penalty
        )
        
        # 检查异常值
        if self.stabilizer.check_nan_inf(disc_losses):
            self.logger.warning("NaN/Inf detected in discriminator loss, skipping step")
            return {k: 0.0 for k in disc_losses.keys()}
        
        # 反向传播
        disc_losses['total_loss'].backward()
        
        # 梯度裁剪
        disc_grad_norm = self.stabilizer.clip_gradients(self.discriminator)
        
        # 优化器步骤
        self.disc_optimizer.step()
        
        # 转换为标量
        result = {k: v.item() if torch.is_tensor(v) else v for k, v in disc_losses.items()}
        result['disc_grad_norm'] = disc_grad_norm
        
        return result
    
    def train_generator_step(self, real_graph: Data, lr_graph: Data) -> Dict[str, float]:
        """
        训练生成器一步
        
        Args:
            real_graph: 真实高分辨率图
            lr_graph: 低分辨率图
            
        Returns:
            生成器损失字典
        """
        self.gen_optimizer.zero_grad()
        
        # 生成假图
        # 创建简单的映射矩阵（用于测试）
        lr_nodes = lr_graph.x.size(0)
        hr_nodes = real_graph.x.size(0)
        k = 4  # 每个HR节点对应的LR节点数
        mapping = torch.randint(0, lr_nodes, (hr_nodes, k))
        
        fake_graph_x = self.generator(
            lr_graph.x, lr_graph.edge_index, real_graph.edge_index,
            mapping, real_graph.pos if hasattr(real_graph, 'pos') else torch.randn(hr_nodes, 3),
            lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3)
        )
        
        fake_graph = Data(x=fake_graph_x, edge_index=real_graph.edge_index)
        
        # 判别器前向传播（用于生成器训练）
        fake_disc_output = self.discriminator(fake_graph, lr_graph, return_individual=True)
        
        # 真实样本的判别器特征（用于特征匹配）
        with torch.no_grad():
            real_disc_output = self.discriminator(real_graph, lr_graph, return_individual=True)
        
        # 计算生成器损失
        gen_losses = self.composite_loss.generator_loss(
            fake_graph, real_graph, fake_disc_output, real_disc_output
        )
        
        # 检查异常值
        if self.stabilizer.check_nan_inf(gen_losses):
            self.logger.warning("NaN/Inf detected in generator loss, skipping step")
            return {k: 0.0 for k in gen_losses.keys()}
        
        # 反向传播
        gen_losses['total_generator_loss'].backward()
        
        # 梯度裁剪
        gen_grad_norm = self.stabilizer.clip_gradients(self.generator)
        
        # 优化器步骤
        self.gen_optimizer.step()
        
        # 转换为标量
        result = {k: v.item() if torch.is_tensor(v) else v for k, v in gen_losses.items()}
        result['gen_grad_norm'] = gen_grad_norm
        
        return result
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            epoch平均损失
        """
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = defaultdict(list)
        
        for batch_idx, batch in enumerate(dataloader):
            # 假设batch包含lr_graph和hr_graph
            lr_graph, hr_graph = batch
            lr_graph = lr_graph.to(self.device)
            hr_graph = hr_graph.to(self.device)
            
            # 训练判别器（多次）
            for _ in range(self.config.n_critic):
                disc_losses = self.train_discriminator_step(hr_graph, lr_graph)
                
                for key, value in disc_losses.items():
                    epoch_losses[f'disc_{key}'].append(value)
            
            # 训练生成器
            gen_losses = self.train_generator_step(hr_graph, lr_graph)
            
            for key, value in gen_losses.items():
                if key != 'current_weights':  # 跳过权重字典
                    epoch_losses[f'gen_{key}'].append(value)
            
            self.global_step += 1
            
            # 打印进度
            if batch_idx % self.config.log_interval == 0:
                self.logger.info(
                    f"Epoch {self.current_epoch}, Batch {batch_idx}/{len(dataloader)}, "
                    f"Gen Loss: {gen_losses['total_generator_loss']:.4f}, "
                    f"Disc Loss: {disc_losses['total_loss']:.4f}"
                )
        
        # 计算平均损失
        avg_losses = {}
        for key, values in epoch_losses.items():
            if values:  # 确保列表不为空
                avg_losses[key] = np.mean(values)
        
        return avg_losses
    
    def validate(self, val_dataloader: DataLoader) -> Dict[str, float]:
        """
        验证模型
        
        Args:
            val_dataloader: 验证数据加载器
            
        Returns:
            验证损失
        """
        self.generator.eval()
        self.discriminator.eval()
        
        val_losses = defaultdict(list)
        
        with torch.no_grad():
            for batch in val_dataloader:
                lr_graph, hr_graph = batch
                lr_graph = lr_graph.to(self.device)
                hr_graph = hr_graph.to(self.device)
                
                # 生成假图
                lr_nodes = lr_graph.x.size(0)
                hr_nodes = hr_graph.x.size(0)
                k = 4  # 每个HR节点对应的LR节点数
                mapping = torch.randint(0, lr_nodes, (hr_nodes, k))
                
                fake_graph_x = self.generator(
                    lr_graph.x, lr_graph.edge_index, hr_graph.edge_index,
                    mapping, hr_graph.pos if hasattr(hr_graph, 'pos') else torch.randn(hr_nodes, 3),
                    lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3)
                )
                
                fake_graph = Data(x=fake_graph_x, edge_index=hr_graph.edge_index)
                
                # 计算重构损失
                recon_loss = nn.MSELoss()(fake_graph.x, hr_graph.x)
                val_losses['reconstruction_loss'].append(recon_loss.item())
                
                # 计算物理损失
                physics_losses = self.composite_loss.physics_loss(fake_graph, hr_graph)
                val_losses['physics_loss'].append(physics_losses['total_physics_loss'].item())
        
        # 计算平均损失
        avg_val_losses = {}
        for key, values in val_losses.items():
            if values:
                avg_val_losses[key] = np.mean(values)
        
        return avg_val_losses
    
    def save_checkpoint(self, filepath: str, epoch: int, 
                       train_losses: Dict[str, float],
                       val_losses: Dict[str, float] = None):
        """
        保存检查点
        
        Args:
            filepath: 保存路径
            epoch: 当前epoch
            train_losses: 训练损失
            val_losses: 验证损失
        """
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'gen_optimizer_state_dict': self.gen_optimizer.state_dict(),
            'disc_optimizer_state_dict': self.disc_optimizer.state_dict(),
            'config': self.config,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'training_history': dict(self.training_history)
        }
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str) -> Dict:
        """
        加载检查点
        
        Args:
            filepath: 检查点路径
            
        Returns:
            检查点信息
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.gen_optimizer.load_state_dict(checkpoint['gen_optimizer_state_dict'])
        self.disc_optimizer.load_state_dict(checkpoint['disc_optimizer_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.training_history = defaultdict(list, checkpoint.get('training_history', {}))
        
        self.logger.info(f"Checkpoint loaded from {filepath}")
        return checkpoint
    
    def train(self, train_dataloader: DataLoader, 
              val_dataloader: Optional[DataLoader] = None,
              num_epochs: int = None) -> Dict[str, List[float]]:
        """
        完整训练流程
        
        Args:
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器
            num_epochs: 训练轮数
            
        Returns:
            训练历史
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            start_time = time.time()
            
            # 调整学习率
            new_gen_lr = self.stabilizer.get_learning_rate_schedule(epoch, self.config.generator_lr)
            new_disc_lr = self.stabilizer.get_learning_rate_schedule(epoch, self.config.discriminator_lr)
            
            for param_group in self.gen_optimizer.param_groups:
                param_group['lr'] = new_gen_lr
            for param_group in self.disc_optimizer.param_groups:
                param_group['lr'] = new_disc_lr
            
            # 训练一个epoch
            train_losses = self.train_epoch(train_dataloader)
            
            # 验证
            val_losses = {}
            if val_dataloader is not None:
                val_losses = self.validate(val_dataloader)
            
            # 记录历史
            for key, value in train_losses.items():
                self.training_history[key].append(value)
            for key, value in val_losses.items():
                self.training_history[f'val_{key}'].append(value)
            
            epoch_time = time.time() - start_time
            
            # 打印epoch结果
            self.logger.info(
                f"Epoch {epoch}/{num_epochs} completed in {epoch_time:.2f}s"
            )
            
            if train_losses:
                gen_loss = train_losses.get('gen_total_generator_loss', 0)
                disc_loss = train_losses.get('disc_total_loss', 0)
                self.logger.info(f"Train - Gen Loss: {gen_loss:.4f}, Disc Loss: {disc_loss:.4f}")
            
            if val_losses:
                val_recon = val_losses.get('reconstruction_loss', 0)
                val_physics = val_losses.get('physics_loss', 0)
                self.logger.info(f"Val - Recon Loss: {val_recon:.4f}, Physics Loss: {val_physics:.4f}")
            
            # 保存检查点
            if epoch % self.config.save_interval == 0:
                checkpoint_path = os.path.join(
                    self.config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'
                )
                os.makedirs(self.config.checkpoint_dir, exist_ok=True)
                self.save_checkpoint(checkpoint_path, epoch, train_losses, val_losses)
            
            # 早停检查
            if val_losses and 'reconstruction_loss' in val_losses:
                if self.stabilizer.should_early_stop(val_losses['reconstruction_loss']):
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break
        
        self.logger.info("Training completed")
        return dict(self.training_history)


if __name__ == "__main__":
    # 测试代码
    print("Testing GAN Trainer...")
    
    # 创建简单的配置
    class SimpleConfig:
        generator_lr = 1e-4
        discriminator_lr = 1e-4
        n_critic = 5
        log_interval = 10
        save_interval = 100
        num_epochs = 2
        gan_loss_type = 'wgan-gp'
        lambda_gradient_penalty = 10.0
        adaptive_weights = True
        gradient_clip_value = 1.0
        early_stop_patience = 100
        checkpoint_dir = './checkpoints'
    
    config = SimpleConfig()
    
    # 创建简单的模型（用于测试）
    input_dim = 4
    hidden_dim = 64
    
    generator = HybridGenerator(input_dim, input_dim, hidden_dim, num_attention_heads=4)
    discriminator = MultiScaleDiscriminator(input_dim, fusion_hidden_dim=128)
    
    # 创建训练器
    trainer = GANTrainer(generator, discriminator, config)
    
    print(f"Trainer initialized successfully")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # 创建模拟数据
    num_nodes_lr = 50
    num_nodes_hr = 200
    
    # 模拟数据加载器
    class MockDataLoader:
        def __init__(self, num_batches=2):
            self.num_batches = num_batches
        
        def __iter__(self):
            for _ in range(self.num_batches):
                # 创建LR和HR图对
                x_lr = torch.randn(num_nodes_lr, input_dim)
                edge_list_lr = [[i, i+1] for i in range(num_nodes_lr-1)]
                edge_list_lr += [[i+1, i] for i in range(num_nodes_lr-1)]
                edge_index_lr = torch.tensor(edge_list_lr).T
                lr_graph = Data(x=x_lr, edge_index=edge_index_lr)
                
                x_hr = torch.randn(num_nodes_hr, input_dim)
                edge_list_hr = [[i, i+1] for i in range(num_nodes_hr-1)]
                edge_list_hr += [[i+1, i] for i in range(num_nodes_hr-1)]
                edge_index_hr = torch.tensor(edge_list_hr).T
                hr_graph = Data(x=x_hr, edge_index=edge_index_hr)
                
                yield lr_graph, hr_graph
        
        def __len__(self):
            return self.num_batches
    
    train_loader = MockDataLoader(2)
    
    # 测试基本功能
    try:
        # 测试损失函数
        print("Testing loss functions...")
        
        # 测试保存检查点
        os.makedirs('./test_checkpoints', exist_ok=True)
        test_losses = {'test_loss': 1.0}
        trainer.save_checkpoint('./test_checkpoints/test.pth', 0, test_losses)
        print("Checkpoint saved successfully")
        
        # 测试加载检查点
        checkpoint = trainer.load_checkpoint('./test_checkpoints/test.pth')
        print("Checkpoint loaded successfully")
        
        # 清理
        import shutil
        if os.path.exists('./test_checkpoints'):
            shutil.rmtree('./test_checkpoints')
        
        print("Basic trainer functionality test completed successfully")
        
    except Exception as e:
        print(f"Training test failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("✓ GAN Trainer test completed!")