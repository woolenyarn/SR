"""
训练监控和可视化实现

该模块实现了训练过程的监控和可视化功能，包括：
1. 训练过程监控工具
2. 损失曲线和指标可视化
3. 模型检查点保存机制
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union, Any
import os
import json
import time
from collections import defaultdict, deque
from pathlib import Path
import logging

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    import tensorboard
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class MetricsTracker:
    """指标跟踪器"""
    
    def __init__(self, window_size: int = 100):
        """
        初始化指标跟踪器
        
        Args:
            window_size: 滑动窗口大小
        """
        self.window_size = window_size
        self.metrics = defaultdict(lambda: deque(maxlen=window_size))
        self.global_metrics = defaultdict(list)
        self.step_count = 0
    
    def update(self, metrics: Dict[str, float], step: Optional[int] = None):
        """
        更新指标
        
        Args:
            metrics: 指标字典
            step: 步数（可选）
        """
        if step is None:
            step = self.step_count
            self.step_count += 1
        
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            
            self.metrics[key].append(value)
            self.global_metrics[key].append((step, value))
    
    def get_current_avg(self, key: str) -> float:
        """
        获取当前窗口的平均值
        
        Args:
            key: 指标名称
            
        Returns:
            平均值
        """
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return np.mean(list(self.metrics[key]))
    
    def get_current_std(self, key: str) -> float:
        """
        获取当前窗口的标准差
        
        Args:
            key: 指标名称
            
        Returns:
            标准差
        """
        if key not in self.metrics or len(self.metrics[key]) < 2:
            return 0.0
        return np.std(list(self.metrics[key]))
    
    def get_history(self, key: str) -> List[Tuple[int, float]]:
        """
        获取指标历史
        
        Args:
            key: 指标名称
            
        Returns:
            (步数, 值)的列表
        """
        return self.global_metrics.get(key, [])
    
    def get_all_keys(self) -> List[str]:
        """获取所有指标名称"""
        return list(self.metrics.keys())


class TrainingMonitor:
    """训练监控器"""
    
    def __init__(self, 
                 log_dir: str = "./logs",
                 experiment_name: str = "gnn_gan_experiment",
                 use_tensorboard: bool = True,
                 use_wandb: bool = False,
                 wandb_project: Optional[str] = None,
                 save_frequency: int = 100):
        """
        初始化训练监控器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
            use_tensorboard: 是否使用TensorBoard
            use_wandb: 是否使用Weights & Biases
            wandb_project: W&B项目名称
            save_frequency: 保存频率
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.save_frequency = save_frequency
        
        # 创建日志目录
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 指标跟踪器
        self.metrics_tracker = MetricsTracker()
        
        # TensorBoard
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        if self.use_tensorboard:
            self.tb_writer = SummaryWriter(
                log_dir=str(self.log_dir / "tensorboard" / experiment_name)
            )
        else:
            self.tb_writer = None
        
        # Weights & Biases
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_project or "gnn-gan-fluid-sr",
                name=experiment_name,
                dir=str(self.log_dir)
            )
        
        # 训练状态
        self.start_time = time.time()
        self.epoch_start_time = None
        self.step_times = deque(maxlen=100)
        
        # 日志记录器
        self.logger = logging.getLogger(f"monitor.{experiment_name}")
    
    def start_epoch(self, epoch: int):
        """开始新的epoch"""
        self.current_epoch = epoch
        self.epoch_start_time = time.time()
        self.logger.info(f"Starting epoch {epoch}")
    
    def end_epoch(self, epoch: int, metrics: Dict[str, float]):
        """结束当前epoch"""
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
            metrics['epoch_time'] = epoch_time
        
        # 更新指标
        self.metrics_tracker.update(metrics, step=epoch)
        
        # 记录到各个后端
        self._log_metrics(metrics, step=epoch, prefix="epoch")
        
        # 打印epoch总结
        self._print_epoch_summary(epoch, metrics)
        
        # 保存可视化
        if epoch % self.save_frequency == 0:
            self.save_plots(epoch)
    
    def log_step(self, step: int, metrics: Dict[str, float]):
        """记录训练步骤"""
        step_start = time.time()
        
        # 更新指标
        self.metrics_tracker.update(metrics, step=step)
        
        # 记录到各个后端
        self._log_metrics(metrics, step=step, prefix="step")
        
        # 记录步骤时间
        if len(self.step_times) > 0:
            step_time = step_start - self.step_times[-1]
            self.step_times.append(step_start)
            metrics['step_time'] = step_time
        else:
            self.step_times.append(step_start)
    
    def _log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """记录指标到各个后端"""
        # TensorBoard
        if self.tb_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    tag = f"{prefix}/{key}" if prefix else key
                    self.tb_writer.add_scalar(tag, value, step)
        
        # Weights & Biases
        if self.use_wandb:
            wandb_metrics = {f"{prefix}_{key}" if prefix else key: value 
                           for key, value in metrics.items() 
                           if isinstance(value, (int, float))}
            wandb.log(wandb_metrics, step=step)
    
    def _print_epoch_summary(self, epoch: int, metrics: Dict[str, float]):
        """打印epoch总结"""
        summary_lines = [f"Epoch {epoch} Summary:"]
        
        # 训练时间
        total_time = time.time() - self.start_time
        epoch_time = metrics.get('epoch_time', 0)
        summary_lines.append(f"  Epoch Time: {epoch_time:.2f}s, Total Time: {total_time:.2f}s")
        
        # 主要指标
        important_metrics = [
            'gen_total_generator_loss', 'disc_total_loss',
            'gen_total_physics_loss', 'gen_total_spectral_loss',
            'val_reconstruction_loss', 'val_physics_loss'
        ]
        
        for metric in important_metrics:
            if metric in metrics:
                avg_val = self.metrics_tracker.get_current_avg(metric)
                summary_lines.append(f"  {metric}: {metrics[metric]:.4f} (avg: {avg_val:.4f})")
        
        # 打印总结
        for line in summary_lines:
            self.logger.info(line)
    
    def save_plots(self, epoch: int):
        """保存可视化图表"""
        plots_dir = self.log_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # 设置matplotlib样式
        plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
        
        # 损失曲线图
        self._plot_loss_curves(plots_dir, epoch)
        
        # 指标对比图
        self._plot_metrics_comparison(plots_dir, epoch)
        
        # 训练稳定性图
        self._plot_training_stability(plots_dir, epoch)
    
    def _plot_loss_curves(self, plots_dir: Path, epoch: int):
        """绘制损失曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Loss Curves (Epoch {epoch})', fontsize=16)
        
        # 生成器损失
        ax = axes[0, 0]
        gen_losses = ['gen_total_generator_loss', 'gen_generator_loss', 
                     'gen_total_physics_loss', 'gen_total_spectral_loss']
        
        for loss_name in gen_losses:
            history = self.metrics_tracker.get_history(loss_name)
            if history:
                steps, values = zip(*history)
                ax.plot(steps, values, label=loss_name.replace('gen_', ''), alpha=0.7)
        
        ax.set_title('Generator Losses')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 判别器损失
        ax = axes[0, 1]
        disc_losses = ['disc_total_loss', 'disc_wgan_loss', 'disc_gradient_penalty']
        
        for loss_name in disc_losses:
            history = self.metrics_tracker.get_history(loss_name)
            if history:
                steps, values = zip(*history)
                ax.plot(steps, values, label=loss_name.replace('disc_', ''), alpha=0.7)
        
        ax.set_title('Discriminator Losses')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 物理损失详细
        ax = axes[1, 0]
        physics_losses = ['gen_divergence_loss', 'gen_nse_loss', 'gen_vorticity_loss']
        
        for loss_name in physics_losses:
            history = self.metrics_tracker.get_history(loss_name)
            if history:
                steps, values = zip(*history)
                ax.plot(steps, values, label=loss_name.replace('gen_', ''), alpha=0.7)
        
        ax.set_title('Physics Losses')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 验证损失
        ax = axes[1, 1]
        val_losses = ['val_reconstruction_loss', 'val_physics_loss']
        
        for loss_name in val_losses:
            history = self.metrics_tracker.get_history(loss_name)
            if history:
                steps, values = zip(*history)
                ax.plot(steps, values, label=loss_name.replace('val_', ''), alpha=0.7)
        
        ax.set_title('Validation Losses')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'loss_curves_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_metrics_comparison(self, plots_dir: Path, epoch: int):
        """绘制指标对比图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Training Metrics Comparison (Epoch {epoch})', fontsize=16)
        
        # 判别器得分对比
        ax = axes[0]
        real_scores = self.metrics_tracker.get_history('disc_real_score_mean')
        fake_scores = self.metrics_tracker.get_history('disc_fake_score_mean')
        
        if real_scores and fake_scores:
            steps_real, values_real = zip(*real_scores)
            steps_fake, values_fake = zip(*fake_scores)
            
            ax.plot(steps_real, values_real, label='Real Score', alpha=0.7)
            ax.plot(steps_fake, values_fake, label='Fake Score', alpha=0.7)
            ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
            
            ax.set_title('Discriminator Scores')
            ax.set_xlabel('Step')
            ax.set_ylabel('Score')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 梯度范数
        ax = axes[1]
        gen_grad = self.metrics_tracker.get_history('gen_grad_norm')
        disc_grad = self.metrics_tracker.get_history('disc_grad_norm')
        
        if gen_grad and disc_grad:
            steps_gen, values_gen = zip(*gen_grad)
            steps_disc, values_disc = zip(*disc_grad)
            
            ax.plot(steps_gen, values_gen, label='Generator', alpha=0.7)
            ax.plot(steps_disc, values_disc, label='Discriminator', alpha=0.7)
            
            ax.set_title('Gradient Norms')
            ax.set_xlabel('Step')
            ax.set_ylabel('Gradient Norm')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'metrics_comparison_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_training_stability(self, plots_dir: Path, epoch: int):
        """绘制训练稳定性图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f'Training Stability Analysis (Epoch {epoch})', fontsize=16)
        
        # 损失稳定性（滑动平均和标准差）
        ax = axes[0]
        
        main_losses = ['gen_total_generator_loss', 'disc_total_loss']
        for loss_name in main_losses:
            history = self.metrics_tracker.get_history(loss_name)
            if len(history) > 10:
                steps, values = zip(*history)
                
                # 计算滑动平均
                window = min(20, len(values) // 4)
                if window > 1:
                    moving_avg = np.convolve(values, np.ones(window)/window, mode='valid')
                    moving_steps = steps[window-1:]
                    
                    ax.plot(moving_steps, moving_avg, 
                           label=f'{loss_name.replace("_", " ").title()} (MA)', alpha=0.8)
        
        ax.set_title('Loss Stability (Moving Average)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 训练时间分析
        ax = axes[1]
        step_times = self.metrics_tracker.get_history('step_time')
        epoch_times = self.metrics_tracker.get_history('epoch_time')
        
        if step_times:
            steps, times = zip(*step_times)
            ax.plot(steps, times, label='Step Time', alpha=0.7)
        
        if epoch_times:
            epochs, times = zip(*epoch_times)
            ax2 = ax.twinx()
            ax2.plot(epochs, times, 'r-', label='Epoch Time', alpha=0.7)
            ax2.set_ylabel('Epoch Time (s)', color='r')
        
        ax.set_title('Training Time Analysis')
        ax.set_xlabel('Step/Epoch')
        ax.set_ylabel('Step Time (s)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'training_stability_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_metrics_json(self, filepath: str):
        """保存指标到JSON文件"""
        metrics_data = {
            'experiment_name': self.experiment_name,
            'total_time': time.time() - self.start_time,
            'metrics': {}
        }
        
        for key in self.metrics_tracker.get_all_keys():
            history = self.metrics_tracker.get_history(key)
            if history:
                metrics_data['metrics'][key] = {
                    'history': history,
                    'current_avg': self.metrics_tracker.get_current_avg(key),
                    'current_std': self.metrics_tracker.get_current_std(key)
                }
        
        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=2)
    
    def close(self):
        """关闭监控器"""
        if self.tb_writer is not None:
            self.tb_writer.close()
        
        if self.use_wandb:
            wandb.finish()
        
        # 保存最终指标
        final_metrics_path = self.log_dir / f"{self.experiment_name}_final_metrics.json"
        self.save_metrics_json(str(final_metrics_path))
        
        self.logger.info(f"Training monitoring completed. Logs saved to {self.log_dir}")


if __name__ == "__main__":
    # 测试代码
    print("Testing Training Monitor...")
    
    # 创建监控器
    monitor = TrainingMonitor(
        log_dir="./test_logs",
        experiment_name="test_experiment",
        use_tensorboard=False,  # 避免依赖问题
        use_wandb=False
    )
    
    print("Monitor initialized successfully")
    
    # 模拟训练过程
    for epoch in range(3):
        monitor.start_epoch(epoch)
        
        # 模拟训练步骤
        for step in range(5):
            global_step = epoch * 5 + step
            
            # 模拟指标
            metrics = {
                'gen_total_generator_loss': np.random.uniform(0.5, 2.0),
                'disc_total_loss': np.random.uniform(0.1, 1.0),
                'gen_total_physics_loss': np.random.uniform(0.01, 0.1),
                'disc_real_score_mean': np.random.uniform(-1, 1),
                'disc_fake_score_mean': np.random.uniform(-1, 1),
                'gen_grad_norm': np.random.uniform(0.1, 2.0),
                'disc_grad_norm': np.random.uniform(0.1, 2.0)
            }
            
            monitor.log_step(global_step, metrics)
        
        # 模拟epoch结束
        epoch_metrics = {
            'gen_total_generator_loss': np.random.uniform(0.5, 2.0),
            'disc_total_loss': np.random.uniform(0.1, 1.0),
            'val_reconstruction_loss': np.random.uniform(0.01, 0.1),
            'val_physics_loss': np.random.uniform(0.001, 0.01)
        }
        
        monitor.end_epoch(epoch, epoch_metrics)
    
    # 保存图表
    monitor.save_plots(2)
    
    # 关闭监控器
    monitor.close()
    
    print("✓ Training Monitor test completed successfully!")
    
    # 清理测试文件
    import shutil
    if os.path.exists('./test_logs'):
        shutil.rmtree('./test_logs')