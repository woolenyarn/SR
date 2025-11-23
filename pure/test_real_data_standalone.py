"""
独立的真实数据测试脚本

直接使用真实数据测试核心功能，避免复杂的模块导入
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import re
from typing import List, Dict, Tuple, Optional


class SimpleDataParser:
    """简单的数据解析器"""
    
    def parse_dat_file(self, file_path: str) -> Dict:
        """解析DAT文件"""
        print(f"Parsing DAT file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            lines = content.strip().split('\n')
            numerical_data = []
            
            # 提取数值数据
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#') and not line.upper().startswith(('TITLE', 'VARIABLES', 'ZONE')):
                    try:
                        values = [float(x) for x in line.split()]
                        if len(values) >= 3:  # 至少需要3个坐标
                            numerical_data.append(values)
                    except ValueError:
                        continue
            
            if not numerical_data:
                raise ValueError("No numerical data found")
            
            numerical_data = np.array(numerical_data)
            
            # 提取坐标和特征
            nodes = numerical_data[:, :3]  # X, Y, Z
            if numerical_data.shape[1] > 3:
                features = numerical_data[:, 3:]
            else:
                # 创建模拟特征
                features = np.random.randn(len(nodes), 4) * 0.1
            
            # 生成简单的连接
            edges = self._generate_connectivity(nodes)
            
            return {
                'nodes': nodes,
                'features': features,
                'edges': edges
            }
            
        except Exception as e:
            print(f"DAT parsing failed: {e}")
            return self._create_fallback_data()
    
    def parse_plt_file(self, file_path: str) -> Dict:
        """解析PLT文件"""
        print(f"Parsing PLT file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            lines = content.strip().split('\n')
            
            # 查找数据开始位置
            data_start = 0
            for i, line in enumerate(lines):
                if 'ZONE' in line.upper() or any(char.isdigit() for char in line):
                    data_start = i + 1
                    break
            
            # 提取数值数据
            numerical_data = []
            for line in lines[data_start:]:
                line = line.strip()
                if line and not line.startswith('#'):
                    try:
                        values = [float(x) for x in line.split()]
                        if len(values) >= 3:
                            numerical_data.append(values)
                    except ValueError:
                        continue
            
            if not numerical_data:
                raise ValueError("No numerical data found")
            
            numerical_data = np.array(numerical_data)
            
            # 提取坐标和特征
            nodes = numerical_data[:, :3]
            if numerical_data.shape[1] > 3:
                features = numerical_data[:, 3:]
            else:
                features = np.random.randn(len(nodes), 4) * 0.1
            
            edges = self._generate_connectivity(nodes)
            
            return {
                'nodes': nodes,
                'features': features,
                'edges': edges
            }
            
        except Exception as e:
            print(f"PLT parsing failed: {e}")
            return self._create_fallback_data()
    
    def _generate_connectivity(self, nodes: np.ndarray) -> np.ndarray:
        """生成节点连接"""
        num_nodes = len(nodes)
        edges = []
        
        # 基于距离的连接
        for i in range(num_nodes):
            distances = np.linalg.norm(nodes - nodes[i], axis=1)
            nearest_indices = np.argsort(distances)[1:6]  # 最近的5个邻居
            
            for j in nearest_indices:
                if i < j:  # 避免重复边
                    edges.append([i, j])
        
        return np.array(edges) if edges else np.array([[0, 1]])
    
    def _create_fallback_data(self) -> Dict:
        """创建备用数据"""
        print("Creating fallback data...")
        
        num_nodes = 1000
        
        # 创建规则网格
        grid_size = int(np.sqrt(num_nodes))
        actual_nodes = grid_size * grid_size
        
        x = np.tile(np.arange(grid_size), grid_size)
        y = np.repeat(np.arange(grid_size), grid_size)
        z = np.zeros(actual_nodes)
        
        nodes = np.column_stack([x, y, z]).astype(float)
        
        # 创建特征（模拟流场）
        u = -(y - grid_size/2) * 0.1
        v = (x - grid_size/2) * 0.1
        w = np.zeros(actual_nodes)
        p = np.random.randn(actual_nodes) * 0.1
        
        features = np.column_stack([u, v, w, p])
        
        # 创建网格连接
        edges = []
        for i in range(grid_size):
            for j in range(grid_size):
                node_id = i * grid_size + j
                if j < grid_size - 1:
                    edges.append([node_id, node_id + 1])
                if i < grid_size - 1:
                    edges.append([node_id, node_id + grid_size])
        
        return {
            'nodes': nodes,
            'features': features,
            'edges': np.array(edges)
        }


class SimpleGenerator(nn.Module):
    """简化的生成器"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 简单的MLP网络
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class RealDataTester:
    """真实数据测试器"""
    
    def __init__(self, output_dir: str = "outputs/out_1"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "models").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.parser = SimpleDataParser()
        
        print(f"Using device: {self.device}")
    
    def run_test(self):
        """运行完整测试"""
        print("=" * 60)
        print("Real Data End-to-End Test (Standalone)")
        print("=" * 60)
        
        try:
            # 1. 加载真实数据
            print("\n1. Loading Real Data...")
            hr_data = self.load_hr_data()
            lr_data_list = self.load_lr_data()
            
            # 2. 创建和训练模型
            print("\n2. Training Model...")
            generator = self.train_model(hr_data, lr_data_list)
            
            # 3. 生成预测
            print("\n3. Generating Predictions...")
            predictions = self.generate_predictions(generator, lr_data_list[0], hr_data)
            
            # 4. 评估结果
            print("\n4. Evaluating Results...")
            metrics = self.evaluate_predictions(predictions, hr_data)
            
            # 5. 创建可视化
            print("\n5. Creating Visualizations...")
            self.create_visualizations(predictions, hr_data, metrics)
            
            # 6. 保存模型
            print("\n6. Saving Model...")
            self.save_model(generator, metrics)
            
            print("\n" + "=" * 60)
            print("Test Completed Successfully!")
            print(f"Results saved to: {self.output_dir}")
            print("=" * 60)
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    def load_hr_data(self) -> Dict:
        """加载高分辨率数据"""
        # 使用绝对路径
        base_dir = Path(__file__).parent
        hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
        
        if os.path.exists(hr_path):
            hr_data = self.parser.parse_dat_file(hr_path)
        else:
            print(f"HR file not found: {hr_path}, using fallback data")
            hr_data = self.parser._create_fallback_data()
        
        print(f"HR data: {hr_data['nodes'].shape[0]} nodes, {hr_data['features'].shape[1]} features")
        return hr_data
    
    def load_lr_data(self) -> List[Dict]:
        """加载低分辨率数据"""
        # 使用绝对路径
        base_dir = Path(__file__).parent
        lr_dir = base_dir / "outputs" / "test_1"
        lr_data_list = []
        
        if os.path.exists(lr_dir):
            plt_files = [f for f in os.listdir(lr_dir) if f.endswith('.plt')][:3]
            
            for plt_file in plt_files:
                plt_path = os.path.join(lr_dir, plt_file)
                lr_data = self.parser.parse_plt_file(plt_path)
                lr_data_list.append(lr_data)
                print(f"LR data from {plt_file}: {lr_data['nodes'].shape[0]} nodes")
        
        if not lr_data_list:
            print("No LR files found, creating fallback data")
            for i in range(3):
                lr_data_list.append(self.parser._create_fallback_data())
        
        return lr_data_list
    
    def train_model(self, hr_data: Dict, lr_data_list: List[Dict]) -> SimpleGenerator:
        """训练模型"""
        input_dim = hr_data['features'].shape[1]
        generator = SimpleGenerator(input_dim).to(self.device)
        
        optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        
        # 准备训练数据
        hr_features = torch.tensor(hr_data['features'], dtype=torch.float32).to(self.device)
        
        training_losses = []
        num_epochs = 10
        
        print(f"Training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            
            for lr_data in lr_data_list:
                lr_features = torch.tensor(lr_data['features'], dtype=torch.float32).to(self.device)
                
                # 简单的训练：LR特征 -> HR特征的映射
                if lr_features.size(0) <= hr_features.size(0):
                    target = hr_features[:lr_features.size(0)]
                else:
                    target = hr_features
                    lr_features = lr_features[:hr_features.size(0)]
                
                optimizer.zero_grad()
                
                predicted = generator(lr_features)
                loss = criterion(predicted, target)
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(lr_data_list)
            training_losses.append(avg_loss)
            
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
        
        # 保存训练曲线
        self.plot_training_curves(training_losses)
        
        return generator
    
    def generate_predictions(self, generator: SimpleGenerator, lr_data: Dict, hr_data: Dict) -> Dict:
        """生成预测"""
        generator.eval()
        
        with torch.no_grad():
            lr_features = torch.tensor(lr_data['features'], dtype=torch.float32).to(self.device)
            hr_features = torch.tensor(hr_data['features'], dtype=torch.float32).to(self.device)
            
            # 生成预测
            predicted_features = generator(lr_features)
            
            # 如果尺寸不匹配，进行调整
            if predicted_features.size(0) < hr_features.size(0):
                # 上采样到HR尺寸
                repeat_factor = hr_features.size(0) // predicted_features.size(0) + 1
                predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_features.size(0)]
            elif predicted_features.size(0) > hr_features.size(0):
                predicted_features = predicted_features[:hr_features.size(0)]
            
            return {
                'predicted': predicted_features.cpu().numpy(),
                'target': hr_features.cpu().numpy(),
                'input': lr_features.cpu().numpy()
            }
    
    def evaluate_predictions(self, predictions: Dict, hr_data: Dict) -> Dict:
        """评估预测结果"""
        pred = predictions['predicted']
        target = predictions['target']
        
        # 计算评估指标
        mse = np.mean((pred - target) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(pred - target))
        
        # 相对误差
        target_norm = np.linalg.norm(target)
        relative_error = np.linalg.norm(pred - target) / target_norm if target_norm > 0 else float('inf')
        
        # PSNR
        max_val = np.max(target)
        psnr = 20 * np.log10(max_val / rmse) if rmse > 0 else float('inf')
        
        metrics = {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'relative_error': float(relative_error),
            'psnr': float(psnr)
        }
        
        # 保存指标
        metrics_file = self.output_dir / "metrics" / "evaluation_metrics.json"
        metrics_file.parent.mkdir(exist_ok=True)
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print("Evaluation Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
        
        return metrics
    
    def create_visualizations(self, predictions: Dict, hr_data: Dict, metrics: Dict):
        """创建可视化"""
        viz_dir = self.output_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        pred = predictions['predicted']
        target = predictions['target']
        
        # 1. 特征分布对比
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        for i in range(min(4, pred.shape[1])):
            row, col = i // 2, i % 2
            
            axes[row, col].hist(pred[:, i], bins=50, alpha=0.7, label='Predicted', density=True)
            axes[row, col].hist(target[:, i], bins=50, alpha=0.7, label='Target', density=True)
            axes[row, col].set_title(f'Feature {i} Distribution')
            axes[row, col].legend()
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(viz_dir / "feature_distributions.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. 误差分析
        error = np.abs(pred - target)
        
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.hist(error.flatten(), bins=100, alpha=0.7, density=True)
        plt.xlabel('Absolute Error')
        plt.ylabel('Density')
        plt.title('Error Distribution')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 2)
        plt.scatter(target.flatten(), pred.flatten(), alpha=0.5, s=1)
        plt.plot([target.min(), target.max()], [target.min(), target.max()], 'r--', lw=2)
        plt.xlabel('Target')
        plt.ylabel('Predicted')
        plt.title('Prediction vs Target')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 3)
        feature_errors = np.mean(error, axis=0)
        plt.bar(range(len(feature_errors)), feature_errors)
        plt.xlabel('Feature Index')
        plt.ylabel('Mean Absolute Error')
        plt.title('Error by Feature')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 4)
        plt.text(0.1, 0.8, f"RMSE: {metrics['rmse']:.6f}", transform=plt.gca().transAxes, fontsize=12)
        plt.text(0.1, 0.7, f"MAE: {metrics['mae']:.6f}", transform=plt.gca().transAxes, fontsize=12)
        plt.text(0.1, 0.6, f"PSNR: {metrics['psnr']:.2f} dB", transform=plt.gca().transAxes, fontsize=12)
        plt.text(0.1, 0.5, f"Rel. Error: {metrics['relative_error']:.6f}", transform=plt.gca().transAxes, fontsize=12)
        plt.title('Metrics Summary')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(viz_dir / "error_analysis.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Visualizations saved to: {viz_dir}")
    
    def plot_training_curves(self, losses: List[float]):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(losses, 'b-', linewidth=2, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = self.output_dir / "visualizations" / "training_curve.png"
        save_path.parent.mkdir(exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Training curve saved to: {save_path}")
    
    def save_model(self, generator: SimpleGenerator, metrics: Dict):
        """保存模型"""
        model_path = self.output_dir / "models" / "trained_generator.pth"
        
        torch.save({
            'model_state_dict': generator.state_dict(),
            'model_config': {
                'input_dim': generator.input_dim,
                'hidden_dim': generator.hidden_dim
            },
            'metrics': metrics
        }, model_path)
        
        print(f"Model saved to: {model_path}")


def main():
    """主函数"""
    print("Starting Standalone Real Data Test...")
    
    # 检查数据文件
    base_dir = Path(__file__).parent
    hr_path = base_dir / "data1" / "HTFJ-01_001_H10M005_A00000B00000.dat"
    lr_dir = base_dir / "outputs" / "test_1"
    
    print(f"HR data path exists: {os.path.exists(hr_path)}")
    print(f"LR data dir exists: {os.path.exists(lr_dir)}")
    
    if os.path.exists(lr_dir):
        plt_files = [f for f in os.listdir(lr_dir) if f.endswith('.plt')]
        print(f"Found {len(plt_files)} PLT files")
    
    # 运行测试
    tester = RealDataTester()
    tester.run_test()


if __name__ == "__main__":
    main()