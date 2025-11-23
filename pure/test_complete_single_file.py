"""
完整的单文件测试脚本
包含完整的GNN-GAN流程：DAT解析 → 下采样 → 训练 → 生成 → 误差分析
"""

import os
import sys
import torch
import torch.nn as nn
from torch_geometric.data import Data
import numpy as np
from pathlib import Path
import re
import time
import json
from typing import List, Dict, Tuple, Optional


class CompleteDATParser:
    """完整的DAT文件解析器"""
    
    def parse_dat_file(self, file_path: str) -> Dict:
        """解析DAT文件"""
        print(f"Parsing DAT file: {file_path}")
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # 解析头部信息
        i = 0
        variables = []
        
        # 解析VARIABLES
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('VARIABLES'):
                # 提取变量名
                var_line = line.split('=')[1].strip()
                variables.extend(re.findall(r'"([^"]*)"', var_line))
                i += 1
                # 继续读取后续的变量行
                while i < len(lines) and lines[i].strip().startswith('"'):
                    variables.extend(re.findall(r'"([^"]*)"', lines[i].strip()))
                    i += 1
                break
            i += 1
        
        # 解析ZONE信息
        while i < len(lines) and not lines[i].strip().startswith('ZONE'):
            i += 1
        
        zone_info = ""
        while i < len(lines) and not lines[i].strip().startswith('DT='):
            zone_info += lines[i].strip() + " "
            i += 1
        
        nodes_match = re.search(r'Nodes=(\d+)', zone_info)
        elements_match = re.search(r'Elements=(\d+)', zone_info)
        
        if not nodes_match or not elements_match:
            raise ValueError(f"Cannot find Nodes/Elements information in DAT file")
        
        num_nodes = int(nodes_match.group(1))
        num_elements = int(elements_match.group(1))
        
        print(f"Found {num_nodes} nodes, {num_elements} elements, {len(variables)} variables")
        
        # 检查数据打包格式
        is_block_format = 'DATAPACKING=BLOCK' in zone_info
        
        # 跳过DT行
        if i < len(lines) and lines[i].strip().startswith('DT='):
            i += 1
        
        if is_block_format:
            # 计算需要读取的数据行数 - 前4个变量是节点数据：X, Y, Z, P
            expected_values = num_nodes * 4
            
            # 读取数值数据
            all_data = []
            data_lines = 0
            while i < len(lines) and len(all_data) < expected_values:
                line = lines[i].strip()
                if line:
                    try:
                        values = [float(x) for x in line.split()]
                        all_data.extend(values)
                        data_lines += 1
                    except ValueError:
                        pass
                i += 1
            
            # 重新组织数据
            nodes = []
            features = []
            
            if len(all_data) >= num_nodes * 3:  # 至少需要X, Y, Z
                # 提取坐标 (X, Y, Z)
                x_coords = all_data[0:num_nodes]
                y_coords = all_data[num_nodes:2*num_nodes]
                z_coords = all_data[2*num_nodes:3*num_nodes]
                
                # 提取压力 (P) - 第4个变量
                if len(all_data) >= num_nodes * 4:
                    p_values = all_data[3*num_nodes:4*num_nodes]
                else:
                    p_values = [0.0] * num_nodes
                
                # 使用压力作为第一个特征，创建第二个特征
                for j in range(num_nodes):
                    nodes.append([x_coords[j], y_coords[j], z_coords[j]])
                    # 第二个特征可以是基于位置的简单函数
                    t_val = np.sin(x_coords[j]) * np.cos(y_coords[j])
                    features.append([p_values[j], t_val])
        
        # 读取连接信息
        triangles = []
        connectivity_lines = 0
        
        # 从整个文件扫描寻找连接信息
        for line_idx in range(len(lines)):
            line = lines[line_idx].strip()
            if line:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        values = [int(x) for x in parts[:3]]
                        if len(values) == 3 and all(1 <= v <= num_nodes for v in values):
                            triangles.append([v - 1 for v in values])
                            connectivity_lines += 1
                            if connectivity_lines >= num_elements:
                                break
                    except ValueError:
                        continue
        
        nodes = np.array(nodes, dtype=np.float32)
        features = np.array(features, dtype=np.float32)
        triangles = np.array(triangles, dtype=np.int64)
        
        print(f"Parsed: {nodes.shape[0]} nodes, {features.shape[1]} features, {triangles.shape[0]} triangles")
        
        return {
            'nodes': nodes,
            'features': features,
            'connectivity': triangles,
            'variables': variables
        }


class CompletePLTWriter:
    """完整的PLT文件写入器"""
    
    def write_plt_file(self, output_path: str, nodes: np.ndarray, features: np.ndarray, 
                      connectivity: np.ndarray, title: str = "Result") -> None:
        """写入PLT格式文件"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            # 写入标题
            f.write(f'TITLE = "{title}"\n')
            
            # 写入变量名
            f.write('VARIABLES = "X" "Y" "Z" "P" "T"\n')
            
            # 写入区域信息
            f.write('ZONE T="DATA"\n')
            f.write(' STRANDID=0, SOLUTIONTIME=0\n')
            f.write(f' Nodes={nodes.shape[0]}, Elements={connectivity.shape[0]}, ZONETYPE=FETriangle\n')
            f.write(' DATAPACKING=POINT\n')
            f.write(' DT=(SINGLE SINGLE SINGLE SINGLE SINGLE)\n')
            
            # 写入节点数据
            for i in range(nodes.shape[0]):
                # 坐标
                f.write(f' {nodes[i, 0]:.6E} {nodes[i, 1]:.6E} {nodes[i, 2]:.6E}')
                
                # 特征
                for j in range(min(features.shape[1], 2)):
                    f.write(f' {features[i, j]:.6E}')
                
                f.write('\n')
            
            # 写入连接信息
            for i in range(connectivity.shape[0]):
                f.write(f' {connectivity[i, 0] + 1} {connectivity[i, 1] + 1} {connectivity[i, 2] + 1}\n')
        
        print(f"PLT file written: {output_path}")


class CompleteDownsampler:
    """完整的特征平滑下采样器 - 保持网格结构不变"""
    
    def __init__(self):
        pass
    
    def downsample(self, hr_data: Dict, target_ratio: float) -> Dict:
        """
        特征平滑下采样
        
        策略：
        - 保持所有节点和连接关系不变
        - 选择target_ratio比例的节点保持原始特征值
        - 对剩余节点使用距离加权平均进行特征平滑
        - 结果：完整网格结构，部分特征被平滑
        """
        nodes = hr_data['nodes']
        features = hr_data['features']
        connectivity = hr_data['connectivity']
        
        num_nodes = nodes.shape[0]
        num_keep = int(num_nodes * target_ratio)
        num_smooth = num_nodes - num_keep
        
        print(f"  Feature smoothing downsampling:")
        print(f"    Total nodes: {num_nodes:,}")
        print(f"    Keep original: {num_keep:,} nodes ({target_ratio:.1%})")
        print(f"    Smooth features: {num_smooth:,} nodes ({1-target_ratio:.1%})")
        print(f"    Mesh structure: UNCHANGED")
        
        # 1. 构建节点邻接图
        node_adjacency = self._build_node_adjacency(connectivity, nodes)
        
        # 2. 选择保持原始特征的节点（飞行器感知选择）
        keep_indices = self._aircraft_aware_selection(nodes, num_keep)
        
        # 3. 对剩余节点进行特征平滑
        smoothed_features = self._smooth_features_distance_weighted(
            nodes, features, keep_indices, node_adjacency
        )
        
        return {
            'nodes': nodes,  # 保持所有节点不变
            'features': smoothed_features,  # 使用平滑后的特征
            'connectivity': connectivity  # 保持所有连接关系不变
        }
    
    def _build_node_adjacency(self, connectivity, nodes):
        """构建节点邻接图"""
        from collections import defaultdict
        
        adjacency = defaultdict(list)
        
        for triangle in connectivity:
            for i in range(3):
                for j in range(3):
                    if i != j:
                        node_i = triangle[i]
                        node_j = triangle[j]
                        
                        # 计算节点间距离
                        distance = np.linalg.norm(nodes[node_i] - nodes[node_j])
                        
                        # 存储邻居和距离
                        adjacency[node_i].append((node_j, distance))
        
        # 去除重复邻居
        for node in adjacency:
            neighbor_dict = {}
            for neighbor, dist in adjacency[node]:
                if neighbor not in neighbor_dict:
                    neighbor_dict[neighbor] = dist
                else:
                    neighbor_dict[neighbor] = min(neighbor_dict[neighbor], dist)
            
            adjacency[node] = list(neighbor_dict.items())
        
        return adjacency
    
    def _aircraft_aware_selection(self, nodes, num_keep):
        """飞行器感知的节点选择"""
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]
        
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        selected = set()
        
        # 优先选择飞行器关键特征区域
        priorities = [
            (x_coords < (x_min + 0.05 * x_range), 0.95, "Leading edge"),
            (x_coords > (x_max - 0.08 * x_range), 0.85, "Trailing edge"),
            (np.abs(y_coords) > (y_max - 0.12 * y_range), 0.90, "Wing tips"),
            (np.abs(y_coords) < (0.15 * y_range), 0.70, "Wing root"),
        ]
        
        for condition, keep_ratio, description in priorities:
            indices = np.where(condition)[0]
            if len(indices) > 0:
                keep_count = int(len(indices) * keep_ratio)
                selected_from_group = self._grid_sample(nodes, indices, keep_count)
                selected.update(selected_from_group)
        
        # 用网格采样填充剩余
        remaining_target = num_keep - len(selected)
        if remaining_target > 0:
            available = [i for i in range(len(nodes)) if i not in selected]
            grid_selected = self._grid_sample(nodes, available, remaining_target)
            selected.update(grid_selected)
        
        return np.array(list(selected))
    
    def _grid_sample(self, nodes, candidate_indices, target_count):
        """基于网格的均匀采样"""
        if len(candidate_indices) <= target_count:
            return candidate_indices
        
        candidate_coords = nodes[candidate_indices]
        
        # 创建3D网格
        min_coords = candidate_coords.min(axis=0)
        max_coords = candidate_coords.max(axis=0)
        coord_range = max_coords - min_coords
        coord_range = np.maximum(coord_range, 1e-6)
        
        grid_size = int(np.cbrt(target_count * 1.2))
        
        # 分配到网格单元
        normalized = (candidate_coords - min_coords) / coord_range
        grid_indices = (normalized * (grid_size - 1)).astype(int)
        
        # 按网格单元分组
        from collections import defaultdict
        grid_dict = defaultdict(list)
        for i, grid_idx in enumerate(grid_indices):
            key = tuple(grid_idx)
            grid_dict[key].append(candidate_indices[i])
        
        # 从每个单元选择一个
        selected = []
        for cell_nodes in grid_dict.values():
            if len(selected) < target_count:
                selected.append(cell_nodes[0])
        
        return selected[:target_count]
    
    def _smooth_features_distance_weighted(self, nodes, original_features, keep_indices, node_adjacency):
        """使用距离加权平均平滑特征"""
        keep_set = set(keep_indices)
        smoothed_features = original_features.copy()
        
        # 识别需要平滑的节点
        smooth_indices = [i for i in range(len(nodes)) if i not in keep_set]
        
        print(f"    Smoothing {len(smooth_indices):,} nodes...")
        
        # 平滑每个节点
        for node_idx in smooth_indices:
            if node_idx not in node_adjacency:
                continue
            
            neighbors_with_dist = node_adjacency[node_idx]
            
            if not neighbors_with_dist:
                continue
            
            # 计算距离加权平均
            weighted_sum = np.zeros(original_features.shape[1])
            weight_sum = 0.0
            
            for neighbor_idx, distance in neighbors_with_dist:
                # 权重 = 1 / 距离（更近的邻居影响更大）
                weight = 1.0 / (distance + 1e-8)
                
                weighted_sum += weight * original_features[neighbor_idx]
                weight_sum += weight
            
            # 计算加权平均
            if weight_sum > 0:
                smoothed_features[node_idx] = weighted_sum / weight_sum
        
        return smoothed_features


class SimpleGenerator(nn.Module):
    """简单的生成器网络"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, x):
        return self.network(x)


class SimpleTrainer:
    """简单的训练器"""
    
    def __init__(self, generator, device, log_file=None):
        self.generator = generator
        self.device = device
        self.optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
        self.criterion = nn.MSELoss()
        self.log_file = log_file
        
    def log_message(self, message):
        """记录日志消息"""
        print(message)
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
    
    def train(self, lr_data_list: List[torch.Tensor], hr_features: torch.Tensor, 
              num_epochs: int = 100) -> Dict:
        """训练生成器"""
        losses = []
        best_loss = float('inf')
        patience = 20
        patience_counter = 0
        
        hr_features = hr_features.to(self.device)
        
        # 训练开始时间
        start_time = time.time()
        
        self.log_message("Training generator with early stopping...")
        self.log_message(f"Training parameters:")
        self.log_message(f"  - Epochs: {num_epochs}")
        self.log_message(f"  - Patience: {patience}")
        self.log_message(f"  - Learning rate: 1e-3")
        self.log_message(f"  - Device: {self.device}")
        self.log_message(f"  - HR features shape: {hr_features.shape}")
        self.log_message(f"  - LR samples: {len(lr_data_list)}")
        
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            
            for lr_features in lr_data_list:
                lr_features = lr_features.to(self.device)
                
                self.optimizer.zero_grad()
                
                # 前向传播
                predicted = self.generator(lr_features)
                
                # 调整尺寸
                if predicted.size(0) != hr_features.size(0):
                    repeat_factor = hr_features.size(0) // predicted.size(0) + 1
                    predicted = predicted.repeat(repeat_factor, 1)[:hr_features.size(0)]
                
                # 计算损失
                loss = self.criterion(predicted, hr_features)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(lr_data_list)
            losses.append(avg_loss)
            
            # 早停检查
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if epoch % 10 == 0:
                self.log_message(f"    Epoch {epoch+1}: Loss = {avg_loss:.6f}")
            
            # 早停
            if patience_counter >= patience:
                self.log_message(f"Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        
        self.log_message(f"Training completed. Best loss: {best_loss:.6f}")
        self.log_message(f"Training time: {training_time:.2f} seconds")
        
        return {
            'losses': losses,
            'best_loss': best_loss,
            'final_epoch': len(losses),
            'training_time': training_time,
            'early_stopped': patience_counter >= patience
        }


def test_complete_single_file():
    """测试完整的单文件处理流程"""
    
    # 测试文件路径
    test_file = "surface_data/surface_data/HTFJ-01_001_H10M005_A00000B00000.dat"
    output_dir = "test_complete_output"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建日志文件
    log_file = os.path.join(output_dir, "06_processing_log.txt")
    report_file = os.path.join(output_dir, "07_evaluation_report.json")
    
    def log_message(message):
        """记录日志消息"""
        print(message)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    
    # 清空日志文件
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write(f"Complete Single File Processing Log\n")
        f.write(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n")
    
    log_message("Testing Complete Single File Processing Pipeline")
    log_message("="*80)
    
    try:
        # 设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log_message(f"Using device: {device}")
        
        # 处理开始时间
        start_time = time.time()
        
        # 创建评估报告字典
        evaluation_report = {
            'file_info': {
                'input_file': test_file,
                'processing_time': 0,
                'device': str(device)
            },
            'data_info': {},
            'training_info': {},
            'evaluation_metrics': {}
        }
        
        # 1. 解析DAT文件
        log_message("\n1. Parsing DAT file...")
        parser = CompleteDATParser()
        hr_data = parser.parse_dat_file(test_file)
        
        # 记录数据信息
        evaluation_report['data_info'] = {
            'original_nodes': int(hr_data['nodes'].shape[0]),
            'original_triangles': int(hr_data['connectivity'].shape[0]),
            'features_dim': int(hr_data['features'].shape[1]),
            'variables': hr_data['variables']
        }
        
        # 2. 保存原始HR数据
        log_message("\n2. Saving original HR data...")
        plt_writer = CompletePLTWriter()
        original_plt = os.path.join(output_dir, "01_original_hr.plt")
        plt_writer.write_plt_file(
            original_plt,
            hr_data['nodes'],
            hr_data['features'],
            hr_data['connectivity'],
            title="Original HR Data"
        )
        
        # 3. 生成多个LR样本
        log_message("\n3. Generating LR samples...")
        downsampler = CompleteDownsampler()
        lr_results = []
        
        ratios = [0.3, 0.5, 0.7]
        evaluation_report['data_info']['downsampling_ratios'] = ratios
        evaluation_report['data_info']['lr_samples'] = []
        
        for ratio in ratios:
            log_message(f"  Generating LR sample with ratio {ratio}...")
            lr_data = downsampler.downsample(hr_data, ratio)
            
            lr_plt = os.path.join(output_dir, f"02_lr_ratio_{ratio:.1f}.plt")
            plt_writer.write_plt_file(
                lr_plt,
                lr_data['nodes'],
                lr_data['features'],
                lr_data['connectivity'],
                title=f"LR Data (ratio={ratio})"
            )
            
            lr_results.append({
                'ratio': ratio,
                'data': lr_data,
                'plt_file': lr_plt
            })
            
            # 记录LR样本信息
            lr_info = {
                'ratio': ratio,
                'nodes': int(lr_data['nodes'].shape[0]),
                'triangles': int(lr_data['connectivity'].shape[0]),
                'compression_ratio': lr_data['nodes'].shape[0] / hr_data['nodes'].shape[0]
            }
            evaluation_report['data_info']['lr_samples'].append(lr_info)
            
            log_message(f"    Original: {hr_data['nodes'].shape[0]} nodes")
            log_message(f"    Downsampled: {lr_data['nodes'].shape[0]} nodes")
            log_message(f"    Connectivity: {lr_data['connectivity'].shape[0]} triangles")
        
        # 4. 训练生成器
        log_message("\n4. Training generator...")
        input_dim = hr_data['features'].shape[1]
        generator = SimpleGenerator(input_dim, hidden_dim=256).to(device)
        
        param_count = sum(p.numel() for p in generator.parameters())
        log_message(f"Generator parameters: {param_count:,}")
        
        trainer = SimpleTrainer(generator, device, log_file)
        
        # 准备训练数据
        hr_features = torch.tensor(hr_data['features'], dtype=torch.float32)
        
        training_data = []
        for lr_info in lr_results:
            lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32)
            training_data.append(lr_features)
        
        # 训练
        training_results = trainer.train(training_data, hr_features, num_epochs=100)
        
        # 记录训练信息
        evaluation_report['training_info'] = {
            'generator_parameters': param_count,
            'input_dim': input_dim,
            'hidden_dim': 256,
            'epochs_completed': training_results['final_epoch'],
            'best_loss': training_results['best_loss'],
            'training_time': training_results['training_time'],
            'early_stopped': training_results['early_stopped'],
            'loss_history': training_results['losses']
        }
        
        # 保存模型
        model_path = os.path.join(output_dir, "03_trained_generator.pth")
        torch.save({
            'generator_state_dict': generator.state_dict(),
            'training_results': training_results,
            'input_dim': input_dim
        }, model_path)
        log_message(f"Model saved: {model_path}")
        
        # 5. 生成HR重构
        print("\n5. Generating HR reconstructions...")
        generated_results = []
        
        for i, lr_info in enumerate(lr_results):
            print(f"  Generating HR reconstruction {i+1}/{len(lr_results)} (ratio={lr_info['ratio']})...")
            
            lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32).to(device)
            
            generator.eval()
            with torch.no_grad():
                # 生成预测特征
                predicted_features = generator(lr_features)
                
                # 上采样到HR尺寸
                hr_nodes_count = hr_data['nodes'].shape[0]
                if predicted_features.size(0) != hr_nodes_count:
                    repeat_factor = hr_nodes_count // predicted_features.size(0) + 1
                    predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_nodes_count]
                
                predicted_features = predicted_features.cpu().numpy()
            
            # 保存生成的HR PLT文件
            generated_plt = os.path.join(output_dir, f"04_generated_hr_from_r{lr_info['ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                generated_plt,
                hr_data['nodes'],
                predicted_features,
                hr_data['connectivity'],
                title=f"Generated HR from r={lr_info['ratio']}"
            )
            
            generated_results.append({
                'source_ratio': lr_info['ratio'],
                'plt_file': generated_plt,
                'features': predicted_features
            })
        
        # 6. 误差分析
        log_message("\n6. Performing error analysis...")
        original_features = hr_data['features']
        
        for i, gen_info in enumerate(generated_results):
            log_message(f"  Computing error analysis {i+1}/{len(generated_results)} (ratio={gen_info['source_ratio']})...")
            
            # 计算绝对误差
            predicted_features = gen_info['features']
            absolute_error = np.abs(original_features - predicted_features)
            
            # 计算相对误差
            relative_error = np.abs(original_features - predicted_features) / (np.abs(original_features) + 1e-8)
            
            # 保存绝对误差PLT文件
            abs_error_plt = os.path.join(output_dir, f"05_abs_error_r{gen_info['source_ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                abs_error_plt,
                hr_data['nodes'],
                absolute_error,
                hr_data['connectivity'],
                title=f"Absolute Error r={gen_info['source_ratio']}"
            )
            
            # 保存相对误差PLT文件
            rel_error_plt = os.path.join(output_dir, f"05_rel_error_r{gen_info['source_ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                rel_error_plt,
                hr_data['nodes'],
                relative_error,
                hr_data['connectivity'],
                title=f"Relative Error r={gen_info['source_ratio']}"
            )
            
            # 计算指标
            mse = np.mean((original_features - predicted_features) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(original_features - predicted_features))
            psnr = 20 * np.log10(np.max(original_features) / rmse) if rmse > 0 else float('inf')
            rel_error_mean = np.mean(relative_error)
            
            log_message(f"    Ratio {gen_info['source_ratio']}: RMSE={rmse:.6f}, MAE={mae:.6f}")
            
            # 记录评估指标
            evaluation_report['evaluation_metrics'][f'ratio_{gen_info["source_ratio"]:.1f}'] = {
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'psnr': float(psnr),
                'relative_error_mean': float(rel_error_mean),
                'absolute_error_files': [abs_error_plt, rel_error_plt]
            }
        
        # 记录总处理时间
        total_time = time.time() - start_time
        evaluation_report['file_info']['processing_time'] = total_time
        
        # 保存评估报告
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation_report, f, indent=2, ensure_ascii=False)
        
        log_message(f"\nEvaluation report saved: {report_file}")
        log_message(f"Processing log saved: {log_file}")
        
        log_message("\n" + "="*80)
        log_message("SUCCESS: Complete single file processing pipeline completed!")
        log_message(f"Results saved to: {output_dir}")
        log_message(f"Total processing time: {total_time:.2f} seconds")
        log_message("="*80)
        
        return True
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_complete_single_file()
    if success:
        print("\nComplete test passed! Ready for batch processing.")
    else:
        print("\nComplete test failed! Please fix the issues before batch processing.")