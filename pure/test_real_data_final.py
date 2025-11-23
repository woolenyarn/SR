"""
最终修正的真实数据端到端测试脚本

严格使用真实数据，生成标准PLT格式输出文件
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
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional

# 添加src路径
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, 'src')
sys.path.insert(0, src_path)

from data.parser import PLTDataParser, DATDataParser
from data.graph_builder import GraphBuilder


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


class RealPLTWriter:
    """真实PLT文件写入器，完全兼容Tecplot格式"""
    
    def write_plt_file(self, output_path: str, nodes: np.ndarray, features: np.ndarray, 
                      connectivity: np.ndarray, title: str = "Generated Result",
                      variables: List[str] = None) -> None:
        """
        写入标准PLT格式文件，完全兼容Tecplot
        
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
        
        print(f"Writing PLT file: {output_path}")
        
        with open(output_path, 'w') as f:
            # 写入标题
            f.write(f'TITLE = "{title}"\n')
            
            # 写入变量名（标准Tecplot格式）
            f.write('VARIABLES = ')
            for i, var in enumerate(variables):
                if i > 0:
                    f.write(' ')
                f.write(f'"{var}"')
            f.write('\n')
            
            # 写入区域信息
            f.write('ZONE T="GENERATED"\n')
            f.write(' STRANDID=0, SOLUTIONTIME=0\n')
            f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
            f.write(' DATAPACKING=POINT\n')
            f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
            
            # 写入节点数据（坐标+特征）
            print(f"Writing {nodes.shape[0]} nodes...")
            for i in tqdm(range(nodes.shape[0]), desc="Writing nodes"):
                # 坐标
                f.write(f' {nodes[i, 0]:.6E} {nodes[i, 1]:.6E} {nodes[i, 2]:.6E}')
                
                # 特征（确保不超过变量数量）
                num_features = min(features.shape[1], len(variables) - 3)
                for j in range(num_features):
                    f.write(f' {features[i, j]:.6E}')
                
                f.write('\n')
            
            # 写入连接信息（1-based索引）
            print(f"Writing {connectivity.shape[0]} elements...")
            for i in tqdm(range(connectivity.shape[0]), desc="Writing elements"):
                f.write(f' {connectivity[i, 0] + 1} {connectivity[i, 1] + 1} {connectivity[i, 2] + 1}\n')
        
        print(f"✅ PLT file written successfully: {output_path}")
    
    def generate_difference_plt(self, original_path: str, generated_path: str, 
                               difference_path: str) -> None:
        """
        生成差值PLT文件，参考generate_difference_plt.py的实现
        
        Args:
            original_path: 原始PLT文件路径
            generated_path: 生成PLT文件路径
            difference_path: 差值PLT文件路径
        """
        print(f"\n📊 Generating Difference PLT File")
        print("=" * 55)
        
        # 解析文件
        parser = PLTDataParser()
        
        print(f"📂 Loading original data: {os.path.basename(original_path)}")
        original_data = parser.parse_plt_file(original_path)
        print(f"   ✓ Original: {original_data['nodes'].shape[0]:,} nodes")
        
        print(f"📂 Loading generated data: {os.path.basename(generated_path)}")
        generated_data = parser.parse_plt_file(generated_path)
        print(f"   ✓ Generated: {generated_data['nodes'].shape[0]:,} nodes")
        
        # 验证兼容性
        if original_data['nodes'].shape[0] != generated_data['nodes'].shape[0]:
            raise ValueError(f"Node count mismatch: {original_data['nodes'].shape[0]} vs {generated_data['nodes'].shape[0]}")
        
        # 计算差值
        print(f"\n🔢 Computing feature differences...")
        original_features = original_data['features']
        generated_features = generated_data['features']
        
        # 绝对差值
        difference_features = np.abs(original_features - generated_features)
        
        # 统计信息
        print(f"\n📈 Difference Statistics:")
        feature_names = original_data['file_info'].variables[3:]  # 跳过X, Y, Z
        
        for i, feature_name in enumerate(feature_names):
            if i < difference_features.shape[1]:
                abs_diff = difference_features[:, i]
                print(f"   {feature_name}:")
                print(f"      Mean absolute diff: {np.mean(abs_diff):.6e}")
                print(f"      Max absolute diff:  {np.max(abs_diff):.6e}")
        
        # 创建差值变量名
        diff_variables = ['X', 'Y', 'Z']
        for feature_name in feature_names:
            diff_variables.append(f"DIFF_{feature_name}")
        
        # 写入差值PLT文件
        self.write_plt_file(
            difference_path,
            original_data['nodes'],
            difference_features,
            original_data['connectivity'],
            title="Difference (Original - Generated)",
            variables=diff_variables
        )
        
        print(f"✅ Difference PLT file created: {difference_path}")


class RealDataTrainer:
    """使用真实数据的训练器"""
    
    def __init__(self, device):
        """初始化训练器"""
        self.device = device
        
    def create_simple_generator(self, input_dim: int, output_dim: int) -> nn.Module:
        """创建简化但有效的生成器"""
        class SimpleUpsampler(nn.Module):
            def __init__(self, input_dim, output_dim, hidden_dim=256):
                super().__init__()
                self.input_dim = input_dim
                self.output_dim = output_dim
                
                # 特征变换网络
                self.feature_transform = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, output_dim)
                )
                
                # 残差连接
                if input_dim == output_dim:
                    self.residual = True
                else:
                    self.residual = False
                    self.residual_proj = nn.Linear(input_dim, output_dim)
            
            def forward(self, x):
                """前向传播"""
                transformed = self.feature_transform(x)
                
                if self.residual:
                    return x + transformed
                else:
                    residual = self.residual_proj(x)
                    return residual + transformed
        
        return SimpleUpsampler(input_dim, output_dim).to(self.device)
    
    def train_model(self, lr_data_list: List[Tuple[Data, Dict]], 
                   hr_data: Tuple[Data, Dict], num_epochs: int = 200) -> nn.Module:
        """训练模型"""
        hr_graph, hr_raw_data = hr_data
        
        input_dim = lr_data_list[0][0].x.size(1)
        output_dim = hr_graph.x.size(1)
        
        # 创建生成器
        generator = self.create_simple_generator(input_dim, output_dim)
        
        # 优化器和损失函数
        optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
        criterion = nn.MSELoss()
        
        print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
        print(f"Training for {num_epochs} epochs...")
        
        # 训练历史
        training_losses = []
        best_loss = float('inf')
        patience = 20
        patience_counter = 0
        
        print(f"Training with early stopping (patience={patience})...")
        
        # 训练循环
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            generator.train()
            
            for lr_graph, lr_raw_data in lr_data_list:
                lr_graph = lr_graph.to(self.device)
                hr_graph_device = hr_graph.to(self.device)
                
                optimizer.zero_grad()
                
                # 前向传播
                predicted_features = generator(lr_graph.x)
                
                # 如果尺寸不匹配，进行插值上采样
                if predicted_features.size(0) != hr_graph_device.x.size(0):
                    # 简单的重复上采样
                    repeat_factor = hr_graph_device.x.size(0) // predicted_features.size(0) + 1
                    predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_graph_device.x.size(0)]
                
                # 计算损失
                loss = criterion(predicted_features, hr_graph_device.x)
                
                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            # 学习率调度
            scheduler.step()
            
            # 记录平均损失
            avg_loss = epoch_loss / num_batches if num_batches > 0 else float('inf')
            training_losses.append(avg_loss)
            
            # 早停检查
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_model_state = generator.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # 打印进度
            if epoch % 10 == 0 or epoch == num_epochs - 1:
                current_lr = scheduler.get_last_lr()[0]
                print(f"Epoch {epoch+1}/{num_epochs}: Loss: {avg_loss:.6f}, Best: {best_loss:.6f}, "
                      f"LR: {current_lr:.2e}, Patience: {patience_counter}/{patience}")
            
            # 早停
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break
        
        # 加载最佳模型
        generator.load_state_dict(best_model_state)
        print(f"Training completed. Best loss: {best_loss:.6f}")
        
        return generator, training_losses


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
        self.plt_writer = RealPLTWriter()
        self.trainer = RealDataTrainer(self.device)
        
        print(f"Using device: {self.device}")
    
    def run_test(self):
        """运行完整测试"""
        print("=" * 60)
        print("Final Real Data End-to-End Test")
        print("=" * 60)
        
        try:
            # 1. 加载真实数据（必须成功）
            print("\n1. Loading Real Data...")
            base_dir = Path(__file__).parent
            hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
            lr_dir = base_dir / "outputs" / "test_1"
            
            if not hr_path.exists():
                raise FileNotFoundError(f"HR data file not found: {hr_path}")
            if not lr_dir.exists():
                raise FileNotFoundError(f"LR data directory not found: {lr_dir}")
            
            hr_graph, hr_raw_data = self.processor.load_hr_data(str(hr_path))
            lr_data_list = self.processor.load_lr_data(str(lr_dir), max_files=5)
            
            if not lr_data_list:
                raise ValueError("Failed to load any LR data")
            
            print(f"✅ Successfully loaded HR data: {hr_graph.x.size(0)} nodes")
            print(f"✅ Successfully loaded {len(lr_data_list)} LR datasets")
            
            # 2. 训练模型
            print("\n2. Training Model...")
            generator, training_losses = self.trainer.train_model(
                lr_data_list, (hr_graph, hr_raw_data), num_epochs=200
            )
            
            # 3. 生成预测结果
            print("\n3. Generating Predictions...")
            self.generate_plt_results(generator, lr_data_list[0], hr_raw_data)
            
            # 4. 评估和可视化
            print("\n4. Evaluation and Visualization...")
            self.evaluate_and_visualize(training_losses, hr_graph, lr_data_list[0][0])
            
            print("\n" + "=" * 60)
            print("✅ Real Data Test Completed Successfully!")
            print(f"📁 All results saved to: {self.output_dir}")
            print("=" * 60)
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def generate_plt_results(self, generator: nn.Module, lr_data: Tuple[Data, Dict], 
                           hr_raw_data: Dict):
        """生成PLT格式的预测结果"""
        lr_graph, lr_raw_data = lr_data
        
        print("Generating PLT format results...")
        
        generator.eval()
        with torch.no_grad():
            lr_graph = lr_graph.to(self.device)
            
            # 生成预测特征
            predicted_features = generator(lr_graph.x)
            
            # 上采样到HR尺寸
            hr_nodes_count = hr_raw_data['nodes'].shape[0]
            if predicted_features.size(0) != hr_nodes_count:
                # 简单的重复上采样
                repeat_factor = hr_nodes_count // predicted_features.size(0) + 1
                predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_nodes_count]
            
            predicted_features = predicted_features.cpu().numpy()
        
        # 获取变量名（处理可能的属性访问问题）
        try:
            if hasattr(hr_raw_data, 'file_info') and hasattr(hr_raw_data['file_info'], 'variables'):
                variables = hr_raw_data['file_info'].variables
            elif 'file_info' in hr_raw_data and 'variables' in hr_raw_data['file_info']:
                variables = hr_raw_data['file_info']['variables']
            else:
                # 默认变量名
                num_features = predicted_features.shape[1]
                variables = ['X', 'Y', 'Z'] + [f'F{i}' for i in range(num_features)]
        except:
            # 安全的默认变量名
            num_features = predicted_features.shape[1]
            variables = ['X', 'Y', 'Z'] + [f'F{i}' for i in range(num_features)]
        
        print(f"Using variables: {variables}")
        
        # 1. 保存生成的PLT文件
        generated_plt_path = self.output_dir / "results" / "generated_result.plt"
        self.plt_writer.write_plt_file(
            str(generated_plt_path),
            hr_raw_data['nodes'],
            predicted_features,
            hr_raw_data['edges'],  # 使用edges而不是connectivity
            title="Generated High-Resolution Result",
            variables=variables
        )
        
        # 2. 保存原始数据为PLT格式（用于对比）
        original_plt_path = self.output_dir / "results" / "original_hr.plt"
        self.plt_writer.write_plt_file(
            str(original_plt_path),
            hr_raw_data['nodes'],
            hr_raw_data['features'],
            hr_raw_data['edges'],  # 使用edges而不是connectivity
            title="Original High-Resolution Data",
            variables=variables
        )
        
        # 3. 生成差值PLT文件
        difference_plt_path = self.output_dir / "results" / "difference.plt"
        self.plt_writer.generate_difference_plt(
            str(original_plt_path),
            str(generated_plt_path),
            str(difference_plt_path)
        )
        
        print(f"\n📁 Generated PLT files:")
        print(f"  ✓ Generated result: {generated_plt_path}")
        print(f"  ✓ Original data: {original_plt_path}")
        print(f"  ✓ Difference: {difference_plt_path}")
    
    def evaluate_and_visualize(self, training_losses: List[float], 
                             hr_graph: Data, lr_graph: Data):
        """评估和可视化"""
        # 1. 绘制训练曲线
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.plot(training_losses, 'b-', linewidth=2)
        plt.title('Training Loss Curve')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        # 2. 数据统计
        plt.subplot(2, 2, 2)
        hr_features = hr_graph.x.detach().cpu().numpy()
        lr_features = lr_graph.x.detach().cpu().numpy()
        
        plt.hist(hr_features.flatten(), bins=100, alpha=0.7, label='HR Data', density=True)
        plt.hist(lr_features.flatten(), bins=100, alpha=0.7, label='LR Data', density=True)
        plt.title('Feature Distribution Comparison')
        plt.xlabel('Feature Value')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. 节点数量对比
        plt.subplot(2, 2, 3)
        categories = ['HR Data', 'LR Data']
        node_counts = [hr_graph.x.size(0), lr_graph.x.size(0)]
        plt.bar(categories, node_counts, color=['blue', 'orange'])
        plt.title('Node Count Comparison')
        plt.ylabel('Number of Nodes')
        for i, count in enumerate(node_counts):
            plt.text(i, count + max(node_counts) * 0.01, f'{count:,}', ha='center')
        plt.grid(True, alpha=0.3)
        
        # 4. 训练收敛分析
        plt.subplot(2, 2, 4)
        if len(training_losses) > 10:
            # 计算滑动平均
            window = min(10, len(training_losses) // 4)
            moving_avg = np.convolve(training_losses, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(training_losses)), moving_avg, 'r-', linewidth=2, label='Moving Average')
            plt.plot(training_losses, 'b-', alpha=0.3, label='Raw Loss')
        else:
            plt.plot(training_losses, 'b-', linewidth=2, label='Training Loss')
        
        plt.title('Training Convergence Analysis')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        plt.tight_layout()
        
        # 保存可视化
        viz_path = self.output_dir / "visualizations" / "comprehensive_analysis.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Comprehensive analysis saved to: {viz_path}")
        
        # 保存训练历史
        history_path = self.output_dir / "metrics" / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump({
                'training_losses': training_losses,
                'final_loss': training_losses[-1] if training_losses else None,
                'best_loss': min(training_losses) if training_losses else None,
                'num_epochs': len(training_losses)
            }, f, indent=2)
        
        print(f"✅ Training history saved to: {history_path}")


def main():
    """主函数"""
    print("Starting Final Real Data Test...")
    
    # 严格检查数据文件存在性
    base_dir = Path(__file__).parent
    hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
    lr_dir = base_dir / "outputs" / "test_1"
    
    print(f"Checking data files...")
    print(f"HR data path: {hr_path}")
    print(f"HR data exists: {hr_path.exists()}")
    print(f"LR data dir: {lr_dir}")
    print(f"LR data dir exists: {lr_dir.exists()}")
    
    if not hr_path.exists():
        print(f"❌ CRITICAL ERROR: HR data file not found!")
        print(f"   Expected: {hr_path}")
        return
    
    if not lr_dir.exists():
        print(f"❌ CRITICAL ERROR: LR data directory not found!")
        print(f"   Expected: {lr_dir}")
        return
    
    # 检查PLT文件
    plt_files = [f for f in os.listdir(lr_dir) if f.endswith('.plt')]
    print(f"Found {len(plt_files)} PLT files in LR directory")
    
    if len(plt_files) == 0:
        print(f"❌ CRITICAL ERROR: No PLT files found in {lr_dir}")
        return
    
    print(f"✅ All data files verified, starting test...")
    
    # 运行测试
    tester = RealDataTester()
    tester.run_test()


if __name__ == "__main__":
    main()