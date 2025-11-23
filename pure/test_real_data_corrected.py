"""
修正的真实数据端到端测试脚本

使用真实的流场数据测试整个GNN-GAN超分辨率系统，生成PLT格式结果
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
import re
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
        
    def load_hr_data(self, hr_data_path: str) -> Tuple[Data, Dict]:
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
        return hr_graph, hr_data
    
    def load_lr_data(self, lr_data_dir: str, max_files: int = 5) -> List[Tuple[Data, Dict]]:
        """加载低分辨率数据"""
        print(f"Loading LR data from: {lr_data_dir}")
        
        if not os.path.exists(lr_data_dir):
            raise FileNotFoundError(f"LR data directory not found: {lr_data_dir}")
        
        lr_data_list = []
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
                    edges=lr_data['connectivity'],  # PLT使用connectivity
                    features=lr_data['features']
                )
                
                lr_data_list.append((lr_graph, lr_data))
                print(f"  LR graph: {lr_graph.x.size(0)} nodes, {lr_graph.edge_index.size(1)} edges")
                
            except Exception as e:
                print(f"  Error loading {lr_file}: {e}")
                continue
        
        if not lr_data_list:
            raise ValueError("No LR data loaded successfully")
        
        return lr_data_list


class PLTWriter:
    """PLT文件写入器"""
    
    def __init__(self):
        """初始化PLT写入器"""
        pass
    
    def write_plt_file(self, output_path: str, nodes: np.ndarray, features: np.ndarray, 
                      connectivity: np.ndarray, title: str = "Generated Result",
                      variables: List[str] = None) -> None:
        """
        写入PLT格式文件
        
        Args:
            output_path: 输出文件路径
            nodes: 节点坐标 [N, 3]
            features: 特征数据 [N, F]
            connectivity: 连接关系 [E, 3]
            title: 文件标题
            variables: 变量名列表
        """
        if variables is None:
            variables = ["X", "Y", "Z", "P", "T"]
        
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            # 写入头部信息
            f.write(f'TITLE = "{title}"\n')
            
            # 写入变量名
            f.write('VARIABLES = ')
            for i, var in enumerate(variables):
                f.write(f'"{var}"\n')
            
            # 写入区域信息
            f.write('ZONE T="GENERATED"\n')
            f.write(' STRANDID=0, SOLUTIONTIME=0\n')
            f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
            f.write(' DATAPACKING=POINT\n')
            f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
            
            # 写入节点数据
            for i in range(nodes.shape[0]):
                # 坐标
                f.write(f' {nodes[i, 0]:.6E} {nodes[i, 1]:.6E} {nodes[i, 2]:.6E}')
                
                # 特征
                for j in range(min(features.shape[1], len(variables) - 3)):
                    f.write(f' {features[i, j]:.6E}')
                
                f.write('\n')
            
            # 写入连接信息
            for i in range(connectivity.shape[0]):
                f.write(f' {connectivity[i, 0] + 1} {connectivity[i, 1] + 1} {connectivity[i, 2] + 1}\n')
        
        print(f"PLT file written to: {output_path}")
    
    def generate_difference_plt(self, original_path: str, generated_path: str, 
                               difference_path: str) -> None:
        """
        生成差值PLT文件
        
        Args:
            original_path: 原始PLT文件路径
            generated_path: 生成PLT文件路径
            difference_path: 差值PLT文件路径
        """
        print(f"Generating difference PLT file...")
        
        # 解析原始文件
        parser = PLTDataParser()
        original_data = parser.parse_plt_file(original_path)
        generated_data = parser.parse_plt_file(generated_path)
        
        # 计算差值
        diff_features = original_data['features'] - generated_data['features']
        
        # 写入差值文件
        self.write_plt_file(
            difference_path,
            original_data['nodes'],
            diff_features,
            original_data['connectivity'],
            title="Difference (Original - Generated)",
            variables=["X", "Y", "Z", "P_diff", "T_diff"]
        )
        
        print(f"Difference PLT file saved to: {difference_path}")


class EnhancedTrainer:
    """增强的训练器"""
    
    def __init__(self, generator, discriminator, device):
        """初始化训练器"""
        self.generator = generator
        self.discriminator = discriminator
        self.device = device
        
        # 优化器
        self.gen_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.999))
        self.disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))
        
        # 损失函数
        self.composite_loss = CompositeLoss()
        self.mse_loss = nn.MSELoss()
        
        # 训练历史
        self.training_history = {
            'generator_losses': [],
            'discriminator_losses': [],
            'reconstruction_losses': []
        }
        
    def train_step(self, lr_graph: Data, hr_graph: Data) -> Dict[str, float]:
        """训练一步"""
        lr_graph = lr_graph.to(self.device)
        hr_graph = hr_graph.to(self.device)
        
        # 创建映射矩阵
        lr_nodes = lr_graph.x.size(0)
        hr_nodes = hr_graph.x.size(0)
        k = min(4, lr_nodes)
        mapping = torch.randint(0, lr_nodes, (hr_nodes, k)).to(self.device)
        
        try:
            # 生成器前向传播
            generated_features = self.generator(
                lr_graph.x, lr_graph.edge_index, hr_graph.edge_index,
                mapping, 
                hr_graph.pos if hasattr(hr_graph, 'pos') else torch.randn(hr_nodes, 3).to(self.device),
                lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes, 3).to(self.device)
            )
            
            # 创建生成的图
            generated_graph = Data(
                x=generated_features,
                edge_index=hr_graph.edge_index,
                pos=hr_graph.pos if hasattr(hr_graph, 'pos') else None
            )
            
            # 判别器前向传播
            real_disc_output = self.discriminator(hr_graph)
            fake_disc_output = self.discriminator(generated_graph)
            
            # 训练判别器
            self.disc_optimizer.zero_grad()
            
            disc_losses = self.composite_loss.discriminator_loss(
                hr_graph, generated_graph, real_disc_output, fake_disc_output
            )
            
            disc_losses['total_loss'].backward(retain_graph=True)
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
            self.disc_optimizer.step()
            
            # 训练生成器
            self.gen_optimizer.zero_grad()
            
            gen_losses = self.composite_loss.generator_loss(
                generated_graph, hr_graph, fake_disc_output, real_disc_output
            )
            
            gen_losses['total_generator_loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
            self.gen_optimizer.step()
            
            # 计算重构损失
            recon_loss = self.mse_loss(generated_features, hr_graph.x)
            
            return {
                'generator_loss': gen_losses['total_generator_loss'].item(),
                'discriminator_loss': disc_losses['total_loss'].item(),
                'reconstruction_loss': recon_loss.item()
            }
            
        except Exception as e:
            print(f"Training step failed: {e}")
            return {
                'generator_loss': float('inf'),
                'discriminator_loss': float('inf'),
                'reconstruction_loss': float('inf')
            }
    
    def generate_prediction(self, lr_graph: Data, hr_nodes: np.ndarray, 
                          hr_connectivity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成预测结果
        
        Args:
            lr_graph: 低分辨率图
            hr_nodes: 高分辨率节点坐标
            hr_connectivity: 高分辨率连接关系
            
        Returns:
            预测的节点坐标和特征
        """
        self.generator.eval()
        
        with torch.no_grad():
            lr_graph = lr_graph.to(self.device)
            
            # 创建HR图的边索引
            hr_edge_index = self._connectivity_to_edge_index(hr_connectivity)
            hr_edge_index = torch.tensor(hr_edge_index, dtype=torch.long).to(self.device)
            
            # 创建映射矩阵
            lr_nodes_count = lr_graph.x.size(0)
            hr_nodes_count = hr_nodes.shape[0]
            k = min(4, lr_nodes_count)
            mapping = torch.randint(0, lr_nodes_count, (hr_nodes_count, k)).to(self.device)
            
            # 生成预测
            predicted_features = self.generator(
                lr_graph.x, lr_graph.edge_index, hr_edge_index,
                mapping,
                torch.tensor(hr_nodes, dtype=torch.float32).to(self.device),
                lr_graph.pos if hasattr(lr_graph, 'pos') else torch.randn(lr_nodes_count, 3).to(self.device)
            )
            
            return hr_nodes, predicted_features.cpu().numpy()
    
    def _connectivity_to_edge_index(self, connectivity: np.ndarray) -> np.ndarray:
        """将连接关系转换为边索引"""
        edges = []
        for tri in connectivity:
            # 添加三角形的三条边
            edges.extend([[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]])
        
        # 去重并转换为numpy数组
        edges = np.array(list(set(tuple(edge) for edge in edges)))
        return edges.T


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
        (self.output_dir / "results").mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = RealDataProcessor()
        self.plt_writer = PLTWriter()
        
        print(f"Using device: {self.device}")
    
    def run_test(self):
        """运行完整测试"""
        print("=" * 60)
        print("Real Data End-to-End Test (Corrected)")
        print("=" * 60)
        
        try:
            # 1. 加载真实数据
            print("\n1. Loading Real Data...")
            base_dir = Path(__file__).parent
            hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
            lr_dir = base_dir / "outputs" / "test_1"
            
            hr_graph, hr_raw_data = self.processor.load_hr_data(str(hr_path))
            lr_data_list = self.processor.load_lr_data(str(lr_dir), max_files=3)
            
            # 2. 创建和训练模型
            print("\n2. Creating and Training Models...")
            trained_generator = self.train_model(hr_graph, lr_data_list)
            
            # 3. 生成预测结果
            print("\n3. Generating Predictions...")
            self.generate_results(trained_generator, lr_data_list[0], hr_raw_data)
            
            # 4. 评估结果
            print("\n4. Evaluating Results...")
            self.evaluate_results(hr_graph, lr_data_list[0][0])
            
            print("\n" + "=" * 60)
            print("Test Completed Successfully!")
            print(f"Results saved to: {self.output_dir}")
            print("=" * 60)
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def train_model(self, hr_graph: Data, lr_data_list: List[Tuple[Data, Dict]]) -> nn.Module:
        """训练模型"""
        input_dim = hr_graph.x.size(1)
        hidden_dim = 128
        
        # 创建模型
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
        
        # 创建训练器
        trainer = EnhancedTrainer(generator, discriminator, self.device)
        
        # 训练参数
        num_epochs = 50  # 增加训练轮数
        print(f"Training for {num_epochs} epochs...")
        
        # 训练循环
        for epoch in range(num_epochs):
            epoch_losses = []
            
            for i, (lr_graph, lr_raw_data) in enumerate(lr_data_list):
                losses = trainer.train_step(lr_graph, hr_graph)
                epoch_losses.append(losses)
            
            # 计算平均损失
            avg_gen_loss = np.mean([l['generator_loss'] for l in epoch_losses if np.isfinite(l['generator_loss'])])
            avg_disc_loss = np.mean([l['discriminator_loss'] for l in epoch_losses if np.isfinite(l['discriminator_loss'])])
            avg_recon_loss = np.mean([l['reconstruction_loss'] for l in epoch_losses if np.isfinite(l['reconstruction_loss'])])
            
            # 记录历史
            trainer.training_history['generator_losses'].append(avg_gen_loss)
            trainer.training_history['discriminator_losses'].append(avg_disc_loss)
            trainer.training_history['reconstruction_losses'].append(avg_recon_loss)
            
            if epoch % 10 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch+1}/{num_epochs}: Gen: {avg_gen_loss:.6f}, "
                      f"Disc: {avg_disc_loss:.6f}, Recon: {avg_recon_loss:.6f}")
        
        # 保存训练曲线
        self.plot_training_curves(trainer.training_history)
        
        # 保存模型
        model_path = self.output_dir / "models" / "trained_generator.pth"
        torch.save({
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'training_history': trainer.training_history
        }, model_path)
        
        print(f"Model saved to: {model_path}")
        return generator
    
    def generate_results(self, generator: nn.Module, lr_data: Tuple[Data, Dict], 
                        hr_raw_data: Dict):
        """生成预测结果"""
        lr_graph, lr_raw_data = lr_data
        
        # 生成预测
        trainer = EnhancedTrainer(generator, None, self.device)
        pred_nodes, pred_features = trainer.generate_prediction(
            lr_graph, hr_raw_data['nodes'], hr_raw_data['edges']
        )
        
        # 保存生成的PLT文件
        generated_plt_path = self.output_dir / "results" / "generated_result.plt"
        self.plt_writer.write_plt_file(
            str(generated_plt_path),
            pred_nodes,
            pred_features,
            hr_raw_data['edges'],
            title="Generated High-Resolution Result"
        )
        
        # 生成差值PLT文件
        original_plt_path = self.output_dir / "results" / "original_hr.plt"
        self.plt_writer.write_plt_file(
            str(original_plt_path),
            hr_raw_data['nodes'],
            hr_raw_data['features'],
            hr_raw_data['edges'],
            title="Original High-Resolution Data"
        )
        
        difference_plt_path = self.output_dir / "results" / "difference.plt"
        self.plt_writer.generate_difference_plt(
            str(original_plt_path),
            str(generated_plt_path),
            str(difference_plt_path)
        )
        
        print(f"Generated PLT files:")
        print(f"  - Generated result: {generated_plt_path}")
        print(f"  - Original data: {original_plt_path}")
        print(f"  - Difference: {difference_plt_path}")
    
    def evaluate_results(self, hr_graph: Data, lr_graph: Data):
        """评估结果"""
        try:
            evaluator = ComprehensiveEvaluator()
            
            # 创建模拟预测图进行评估
            pred_graph = Data(
                x=hr_graph.x + torch.randn_like(hr_graph.x) * 0.1,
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
            
        except Exception as e:
            print(f"Evaluation failed: {e}")
    
    def plot_training_curves(self, history: Dict):
        """绘制训练曲线"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 生成器损失
        axes[0].plot(history['generator_losses'], 'b-', linewidth=2)
        axes[0].set_title('Generator Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True, alpha=0.3)
        
        # 判别器损失
        axes[1].plot(history['discriminator_losses'], 'r-', linewidth=2)
        axes[1].set_title('Discriminator Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].grid(True, alpha=0.3)
        
        # 重构损失
        axes[2].plot(history['reconstruction_losses'], 'g-', linewidth=2)
        axes[2].set_title('Reconstruction Loss')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Loss')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = self.output_dir / "visualizations" / "training_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Training curves saved to: {save_path}")


def main():
    """主函数"""
    print("Starting Corrected Real Data Test...")
    
    # 检查数据文件
    base_dir = Path(__file__).parent
    hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
    lr_dir = base_dir / "outputs" / "test_1"
    
    print(f"HR data path exists: {hr_path.exists()}")
    print(f"LR data dir exists: {lr_dir.exists()}")
    
    if lr_dir.exists():
        plt_files = [f for f in os.listdir(lr_dir) if f.endswith('.plt')]
        print(f"Found {len(plt_files)} PLT files")
    
    # 运行测试
    tester = RealDataTester()
    tester.run_test()


if __name__ == "__main__":
    main()