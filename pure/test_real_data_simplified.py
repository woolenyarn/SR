"""
真实数据端到端测试脚本（简化版）

使用真实的流场数据测试整个GNN-GAN超分辨率系统
"""

import os
import sys
import torch
import torch.nn as nn
from torch_geometric.data import Data
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from typing import List, Dict, Tuple, Optional

# 添加src路径到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

# 导入模块
from data.parser import PLTDataParser, DATDataParser
from data.graph_builder import GraphBuilder
from models.hybrid_generator import HybridGenerator
from models.multi_scale_discriminator import MultiScaleDiscriminator
from training.trainer import GANTrainer
from training.losses import CompositeLoss
from training.monitor import TrainingMonitor
from evaluation.metrics import ComprehensiveEvaluator
from evaluation.visualization import ComprehensiveVisualizer
from utils.config import TrainingConfig


class RealDataProcessor:
    """真实数据处理器"""
    
    def __init__(self):
        """初始化数据处理器"""
        self.dat_parser = DATDataParser()
        self.plt_parser = PLTDataParser()
        self.graph_builder = GraphBuilder()
        
    def load_hr_data(self, hr_data_path: str) -> Data:
        """加载高分辨率数据"""
        print(f"Loading HR data from: {hr_data_path}")
        
        if not os.path.exists(hr_data_path):
            raise FileNotFoundError(f"HR data file not found: {hr_data_path}")
        
        # 解析DAT文件
        hr_data = self.dat_parser.parse_dat_file(hr_data_path)
        
        # 构建图
        hr_graph = self.graph_builder.build_graph(
            nodes=hr_data['nodes'],
            edges=hr_data['edges'],
            features=hr_data['features']
        )
        
        print(f"HR graph: {hr_graph.x.size(0)} nodes, {hr_graph.edge_index.size(1)} edges")
        return hr_graph
    
    def load_lr_data(self, lr_data_dir: str, max_files: int = 5) -> List[Data]:
        """加载低分辨率数据"""
        print(f"Loading LR data from: {lr_data_dir}")
        
        if not os.path.exists(lr_data_dir):
            raise FileNotFoundError(f"LR data directory not found: {lr_data_dir}")
        
        lr_graphs = []
        lr_files = sorted([f for f in os.listdir(lr_data_dir) if f.endswith('.plt')])
        
        print(f"Found {len(lr_files)} PLT files")
        
        for i, lr_file in enumerate(lr_files[:max_files]):
            lr_path = os.path.join(lr_data_dir, lr_file)
            print(f"Loading {lr_file}...")
            
            try:
                # 解析PLT文件
                lr_data = self.plt_parser.parse_plt_file(lr_path)
                
                # 构建图
                lr_graph = self.graph_builder.build_graph(
                    nodes=lr_data['nodes'],
                    edges=lr_data['edges'],
                    features=lr_data['features']
                )
                
                lr_graphs.append(lr_graph)
                print(f"  LR graph: {lr_graph.x.size(0)} nodes, {lr_graph.edge_index.size(1)} edges")
                
            except Exception as e:
                print(f"  Error loading {lr_file}: {e}")
                continue
        
        return lr_graphs


class SimpleTrainer:
    """简化的训练器"""
    
    def __init__(self, generator, discriminator, device):
        """初始化训练器"""
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        
        # 优化器
        self.gen_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
        self.disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
        
        # 损失函数
        self.mse_loss = nn.MSELoss()
        
    def train_step(self, lr_graph: Data, hr_graph: Data) -> Dict[str, float]:
        """训练一步"""
        lr_graph = lr_graph.to(self.device)
        hr_graph = hr_graph.to(self.device)
        
        # 创建映射矩阵（简化版本）
        lr_nodes = lr_graph.x.size(0)
        hr_nodes = hr_graph.x.size(0)
        k = 4
        mapping = torch.randint(0, lr_nodes, (hr_nodes, k)).to(self.device)
        
        # 生成器前向传播
        try:
            generated_features = self.generator(
                lr_graph.x, lr_graph.edge_index, hr_graph.edge_index,
                mapping, 
                hr_graph.pos if hasattr(hr_graph, 'pos') else torch.randn(hr_nodes, 3).to(self.device),
                lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3).to(self.device)
            )
            
            # 计算重构损失
            recon_loss = self.mse_loss(generated_features, hr_graph.x)
            
            # 更新生成器
            self.gen_optimizer.zero_grad()
            recon_loss.backward()
            self.gen_optimizer.step()
            
            return {
                'generator_loss': recon_loss.item(),
                'discriminator_loss': 0.0  # 简化版本暂不使用判别器
            }
            
        except Exception as e:
            print(f"Training step failed: {e}")
            return {'generator_loss': float('inf'), 'discriminator_loss': 0.0}


class RealDataTester:
    """真实数据测试器"""
    
    def __init__(self, output_dir: str = "outputs/out_1"):
        """初始化测试器"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "models").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
    def run_test(self):
        """运行完整测试"""
        print("=" * 60)
        print("Real Data End-to-End Test")
        print("=" * 60)
        
        try:
            # 1. 数据加载
            print("\n1. Loading Real Data...")
            processor = RealDataProcessor()
            
            hr_graph = processor.load_hr_data("data1/HTFJ-01_001_H10M005_A00000B00000.dat")
            lr_graphs = processor.load_lr_data("outputs/test_1", max_files=3)
            
            if not lr_graphs:
                raise ValueError("No LR data loaded successfully")
            
            # 2. 模型创建
            print("\n2. Creating Models...")
            input_dim = hr_graph.x.size(1)
            hidden_dim = 128
            
            generator = HybridGenerator(
                input_channels=input_dim,
                output_channels=input_dim,
                hidden_dim=hidden_dim,
                num_attention_heads=8
            ).to(self.device)
            
            discriminator = MultiScaleDiscriminator(
                input_dim=input_dim,
                fusion_hidden_dim=hidden_dim
            ).to(self.device)
            
            print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
            print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
            
            # 3. 训练测试
            print("\n3. Training Test...")
            trainer = SimpleTrainer(generator, discriminator, self.device)
            
            training_losses = []
            num_epochs = 3
            
            for epoch in range(num_epochs):
                epoch_losses = []
                
                for i, lr_graph in enumerate(lr_graphs):
                    losses = trainer.train_step(lr_graph, hr_graph)
                    epoch_losses.append(losses)
                    
                    print(f"Epoch {epoch}, Step {i}: Gen Loss: {losses['generator_loss']:.6f}")
                
                # 计算平均损失
                avg_gen_loss = np.mean([l['generator_loss'] for l in epoch_losses if np.isfinite(l['generator_loss'])])
                training_losses.append(avg_gen_loss)
                
                print(f"Epoch {epoch} Average Generator Loss: {avg_gen_loss:.6f}")
            
            # 4. 保存训练曲线
            print("\n4. Saving Training Curves...")
            self.plot_training_curves(training_losses)
            
            # 5. 生成预测结果
            print("\n5. Generating Predictions...")
            self.generate_predictions(generator, lr_graphs[0], hr_graph)
            
            # 6. 评估和可视化
            print("\n6. Evaluation and Visualization...")
            self.evaluate_results(lr_graphs[0], hr_graph, generator)
            
            # 7. 保存模型
            print("\n7. Saving Model...")
            model_path = self.output_dir / "models" / "final_model.pth"
            torch.save({
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'training_losses': training_losses
            }, model_path)
            
            print(f"Model saved to: {model_path}")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
        
        print("\n" + "=" * 60)
        print("Test Completed!")
        print(f"Results saved to: {self.output_dir}")
        print("=" * 60)
    
    def plot_training_curves(self, losses: List[float]):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'b-', linewidth=2, label='Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = self.output_dir / "visualizations" / "training_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Training curves saved to: {save_path}")
    
    def generate_predictions(self, generator: nn.Module, lr_graph: Data, hr_graph: Data):
        """生成预测结果"""
        generator.eval()
        
        with torch.no_grad():
            lr_graph = lr_graph.to(self.device)
            hr_graph = hr_graph.to(self.device)
            
            # 创建映射矩阵
            lr_nodes = lr_graph.x.size(0)
            hr_nodes = hr_graph.x.size(0)
            k = 4
            mapping = torch.randint(0, lr_nodes, (hr_nodes, k)).to(self.device)
            
            try:
                predicted_features = generator(
                    lr_graph.x, lr_graph.edge_index, hr_graph.edge_index,
                    mapping,
                    hr_graph.pos if hasattr(hr_graph, 'pos') else torch.randn(hr_nodes, 3).to(self.device),
                    lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3).to(self.device)
                )
                
                # 保存预测结果
                pred_data = {
                    'predicted_features': predicted_features.cpu().numpy(),
                    'target_features': hr_graph.x.cpu().numpy(),
                    'lr_features': lr_graph.x.cpu().numpy()
                }
                
                save_path = self.output_dir / "predictions.npz"
                np.savez(save_path, **pred_data)
                
                print(f"Predictions saved to: {save_path}")
                
            except Exception as e:
                print(f"Prediction generation failed: {e}")
    
    def evaluate_results(self, lr_graph: Data, hr_graph: Data, generator: nn.Module):
        """评估结果"""
        try:
            # 创建评估器
            evaluator = ComprehensiveEvaluator()
            
            # 生成预测图
            generator.eval()
            with torch.no_grad():
                lr_graph = lr_graph.to(self.device)
                hr_graph = hr_graph.to(self.device)
                
                lr_nodes = lr_graph.x.size(0)
                hr_nodes = hr_graph.x.size(0)
                k = 4
                mapping = torch.randint(0, lr_nodes, (hr_nodes, k)).to(self.device)
                
                predicted_features = generator(
                    lr_graph.x, lr_graph.edge_index, hr_graph.edge_index,
                    mapping,
                    hr_graph.pos if hasattr(hr_graph, 'pos') else torch.randn(hr_nodes, 3).to(self.device),
                    lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3).to(self.device)
                )
                
                pred_graph = Data(
                    x=predicted_features,
                    edge_index=hr_graph.edge_index,
                    pos=hr_graph.pos if hasattr(hr_graph, 'pos') else None
                )
            
            # 计算评估指标
            metrics = evaluator.evaluate(pred_graph, hr_graph)
            
            # 保存指标
            metrics_dict = {k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()}
            
            metrics_file = self.output_dir / "metrics" / "evaluation_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(metrics_dict, f, indent=2)
            
            print(f"Evaluation metrics saved to: {metrics_file}")
            
            # 打印主要指标
            print("Key evaluation metrics:")
            key_metrics = ['rmse', 'mae', 'psnr']
            for metric in key_metrics:
                if metric in metrics_dict:
                    print(f"  {metric}: {metrics_dict[metric]:.6f}")
            
            # 创建简单的可视化
            self.create_simple_visualization(pred_graph, hr_graph)
            
        except Exception as e:
            print(f"Evaluation failed: {e}")
    
    def create_simple_visualization(self, pred_graph: Data, target_graph: Data):
        """创建简单的可视化"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # 预测特征分布
            pred_features = pred_graph.x.detach().cpu().numpy()
            target_features = target_graph.x.detach().cpu().numpy()
            
            for i in range(min(4, pred_features.shape[1])):
                row, col = i // 2, i % 2
                
                axes[row, col].hist(pred_features[:, i], bins=50, alpha=0.7, label='Predicted', density=True)
                axes[row, col].hist(target_features[:, i], bins=50, alpha=0.7, label='Target', density=True)
                axes[row, col].set_title(f'Feature {i} Distribution')
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            save_path = self.output_dir / "visualizations" / "feature_comparison.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Feature comparison saved to: {save_path}")
            
            # 误差分析
            error = np.abs(pred_features - target_features)
            
            plt.figure(figsize=(10, 6))
            plt.hist(error.flatten(), bins=100, alpha=0.7, density=True)
            plt.xlabel('Absolute Error')
            plt.ylabel('Density')
            plt.title('Prediction Error Distribution')
            plt.grid(True, alpha=0.3)
            
            error_path = self.output_dir / "visualizations" / "error_distribution.png"
            plt.savefig(error_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"Error distribution saved to: {error_path}")
            
        except Exception as e:
            print(f"Visualization creation failed: {e}")


def main():
    """主函数"""
    print("Starting Real Data Test with Actual Files...")
    
    # 检查数据文件
    hr_data_path = "data1/HTFJ-01_001_H10M005_A00000B00000.dat"
    lr_data_dir = "outputs/test_1"
    
    if not os.path.exists(hr_data_path):
        print(f"ERROR: HR data file not found: {hr_data_path}")
        return
    
    if not os.path.exists(lr_data_dir):
        print(f"ERROR: LR data directory not found: {lr_data_dir}")
        return
    
    # 运行测试
    tester = RealDataTester()
    tester.run_test()


if __name__ == "__main__":
    main()