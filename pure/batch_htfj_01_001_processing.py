"""
批量处理HTFJ-01_001系列DAT文件
每个文件的结果放在单独的文件夹中，最后汇聚到一个大文件夹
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
import shutil
from typing import List, Dict, Tuple, Optional
from glob import glob


class CompleteDATParser:
    """完整的DAT文件解析器"""
    
    def parse_dat_file(self, file_path: str) -> Dict:
        """解析DAT文件"""
        print(f"Parsing DAT file: {os.path.basename(file_path)}")
        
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
        
        print(f"  Parsed: {nodes.shape[0]} nodes, {features.shape[1]} features, {triangles.shape[0]} triangles")
        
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


class CompleteDownsampler:
    """完整的特征平滑下采样器 - 保持网格结构不变"""
    
    def __init__(self):
        pass
    
    def downsample(self, hr_data: Dict, target_ratio: float) -> Dict:
        """特征平滑下采样"""
        nodes = hr_data['nodes']
        features = hr_data['features']
        connectivity = hr_data['connectivity']
        
        num_nodes = nodes.shape[0]
        num_keep = int(num_nodes * target_ratio)
        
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
              num_epochs: int = 50) -> Dict:
        """训练生成器"""
        losses = []
        best_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        hr_features = hr_features.to(self.device)
        
        # 训练开始时间
        start_time = time.time()
        
        self.log_message("    Training generator with early stopping...")
        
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
                self.log_message(f"      Epoch {epoch+1}: Loss = {avg_loss:.6f}")
            
            # 早停
            if patience_counter >= patience:
                self.log_message(f"    Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        
        self.log_message(f"    Training completed. Best loss: {best_loss:.6f}")
        self.log_message(f"    Training time: {training_time:.2f} seconds")
        
        return {
            'losses': losses,
            'best_loss': best_loss,
            'final_epoch': len(losses),
            'training_time': training_time,
            'early_stopped': patience_counter >= patience
        }


class BatchHTFJProcessor:
    """批量处理HTFJ-01_001系列文件"""
    
    def __init__(self, input_dir: str = "surface_data/surface_data", 
                 output_base_dir: str = "batch_htfj_01_001_results"):
        self.input_dir = Path(input_dir)
        self.output_base_dir = Path(output_base_dir)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建输出目录
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.parser = CompleteDATParser()
        self.plt_writer = CompletePLTWriter()
        self.downsampler = CompleteDownsampler()
        
        print(f"Batch HTFJ Processor initialized")
        print(f"Input directory: {self.input_dir}")
        print(f"Output directory: {self.output_base_dir}")
        print(f"Device: {self.device}")
    
    def get_htfj_files(self) -> List[Path]:
        """获取所有HTFJ-01_001开头的DAT文件"""
        pattern = str(self.input_dir / "HTFJ-01_001*.dat")
        files = [Path(f) for f in glob(pattern)]
        files.sort()
        print(f"Found {len(files)} HTFJ-01_001 DAT files")
        return files
    
    def process_single_file(self, dat_file: Path) -> Dict:
        """处理单个DAT文件"""
        file_stem = dat_file.stem
        file_output_dir = self.output_base_dir / file_stem
        file_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建日志文件
        log_file = file_output_dir / "processing_log.txt"
        report_file = file_output_dir / "evaluation_report.json"
        
        def log_message(message):
            """记录日志消息"""
            print(message)
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        
        # 清空日志文件
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"Processing Log for {file_stem}\n")
            f.write(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n")
        
        log_message(f"Processing: {file_stem}")
        log_message("="*80)
        
        start_time = time.time()
        
        # 创建评估报告字典
        evaluation_report = {
            'file_info': {
                'input_file': str(dat_file),
                'file_stem': file_stem,
                'processing_time': 0,
                'device': str(self.device)
            },
            'data_info': {},
            'training_info': {},
            'evaluation_metrics': {}
        }
        
        try:
            # 1. 解析DAT文件
            log_message("1. Parsing DAT file...")
            hr_data = self.parser.parse_dat_file(str(dat_file))
            
            # 记录数据信息
            evaluation_report['data_info'] = {
                'original_nodes': int(hr_data['nodes'].shape[0]),
                'original_triangles': int(hr_data['connectivity'].shape[0]),
                'features_dim': int(hr_data['features'].shape[1]),
                'variables': hr_data['variables']
            }
            
            # 2. 保存原始HR数据
            log_message("2. Saving original HR data...")
            original_plt = file_output_dir / "01_original_hr.plt"
            self.plt_writer.write_plt_file(
                str(original_plt),
                hr_data['nodes'],
                hr_data['features'],
                hr_data['connectivity'],
                title=f"Original HR: {file_stem}"
            )
            
            # 3. 生成多个LR样本
            log_message("3. Generating LR samples...")
            lr_results = []
            ratios = [0.3, 0.5, 0.7]
            evaluation_report['data_info']['downsampling_ratios'] = ratios
            evaluation_report['data_info']['lr_samples'] = []
            
            for ratio in ratios:
                log_message(f"  Generating LR sample with ratio {ratio}...")
                lr_data = self.downsampler.downsample(hr_data, ratio)
                
                lr_plt = file_output_dir / f"02_lr_ratio_{ratio:.1f}.plt"
                self.plt_writer.write_plt_file(
                    str(lr_plt),
                    lr_data['nodes'],
                    lr_data['features'],
                    lr_data['connectivity'],
                    title=f"LR Data (ratio={ratio}): {file_stem}"
                )
                
                lr_results.append({
                    'ratio': ratio,
                    'data': lr_data,
                    'plt_file': str(lr_plt)
                })
                
                # 记录LR样本信息
                lr_info = {
                    'ratio': ratio,
                    'nodes': int(lr_data['nodes'].shape[0]),
                    'triangles': int(lr_data['connectivity'].shape[0]),
                    'compression_ratio': lr_data['nodes'].shape[0] / hr_data['nodes'].shape[0]
                }
                evaluation_report['data_info']['lr_samples'].append(lr_info)
            
            # 4. 训练生成器
            log_message("4. Training generator...")
            input_dim = hr_data['features'].shape[1]
            generator = SimpleGenerator(input_dim, hidden_dim=256).to(self.device)
            
            param_count = sum(p.numel() for p in generator.parameters())
            log_message(f"  Generator parameters: {param_count:,}")
            
            trainer = SimpleTrainer(generator, self.device, log_file)
            
            # 准备训练数据
            hr_features = torch.tensor(hr_data['features'], dtype=torch.float32)
            
            training_data = []
            for lr_info in lr_results:
                lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32)
                training_data.append(lr_features)
            
            # 训练
            training_results = trainer.train(training_data, hr_features, num_epochs=50)
            
            # 记录训练信息
            evaluation_report['training_info'] = {
                'generator_parameters': param_count,
                'input_dim': input_dim,
                'hidden_dim': 256,
                'epochs_completed': training_results['final_epoch'],
                'best_loss': training_results['best_loss'],
                'training_time': training_results['training_time'],
                'early_stopped': training_results['early_stopped']
            }
            
            # 保存模型
            model_path = file_output_dir / "03_trained_generator.pth"
            torch.save({
                'generator_state_dict': generator.state_dict(),
                'training_results': training_results,
                'input_dim': input_dim
            }, model_path)
            log_message(f"  Model saved: {model_path}")
            
            # 5. 生成HR重构
            log_message("5. Generating HR reconstructions...")
            generated_results = []
            
            for i, lr_info in enumerate(lr_results):
                log_message(f"  Generating HR reconstruction {i+1}/{len(lr_results)} (ratio={lr_info['ratio']})...")
                
                lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32).to(self.device)
                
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
                generated_plt = file_output_dir / f"04_generated_hr_from_r{lr_info['ratio']:.1f}.plt"
                self.plt_writer.write_plt_file(
                    str(generated_plt),
                    hr_data['nodes'],
                    predicted_features,
                    hr_data['connectivity'],
                    title=f"Generated HR from r={lr_info['ratio']}: {file_stem}"
                )
                
                generated_results.append({
                    'source_ratio': lr_info['ratio'],
                    'plt_file': str(generated_plt),
                    'features': predicted_features
                })
            
            # 6. 误差分析
            log_message("6. Performing error analysis...")
            original_features = hr_data['features']
            
            for i, gen_info in enumerate(generated_results):
                log_message(f"  Computing error analysis {i+1}/{len(generated_results)} (ratio={gen_info['source_ratio']})...")
                
                # 计算绝对误差
                predicted_features = gen_info['features']
                absolute_error = np.abs(original_features - predicted_features)
                
                # 计算相对误差
                relative_error = np.abs(original_features - predicted_features) / (np.abs(original_features) + 1e-8)
                
                # 保存绝对误差PLT文件
                abs_error_plt = file_output_dir / f"05_abs_error_r{gen_info['source_ratio']:.1f}.plt"
                self.plt_writer.write_plt_file(
                    str(abs_error_plt),
                    hr_data['nodes'],
                    absolute_error,
                    hr_data['connectivity'],
                    title=f"Absolute Error r={gen_info['source_ratio']}: {file_stem}"
                )
                
                # 保存相对误差PLT文件
                rel_error_plt = file_output_dir / f"05_rel_error_r{gen_info['source_ratio']:.1f}.plt"
                self.plt_writer.write_plt_file(
                    str(rel_error_plt),
                    hr_data['nodes'],
                    relative_error,
                    hr_data['connectivity'],
                    title=f"Relative Error r={gen_info['source_ratio']}: {file_stem}"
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
                    'relative_error_mean': float(rel_error_mean)
                }
            
            # 记录总处理时间
            total_time = time.time() - start_time
            evaluation_report['file_info']['processing_time'] = total_time
            
            # 保存评估报告
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(evaluation_report, f, indent=2, ensure_ascii=False)
            
            log_message(f"Evaluation report saved: {report_file}")
            log_message(f"Processing completed in {total_time:.2f} seconds")
            log_message("="*80)
            
            return {
                'status': 'success',
                'file_stem': file_stem,
                'output_dir': str(file_output_dir),
                'processing_time': total_time,
                'evaluation_report': evaluation_report
            }
            
        except Exception as e:
            error_msg = f"Error processing {file_stem}: {e}"
            log_message(error_msg)
            import traceback
            traceback.print_exc()
            
            return {
                'status': 'failed',
                'file_stem': file_stem,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def run_batch_processing(self):
        """运行批量处理"""
        print("\n" + "="*100)
        print("BATCH PROCESSING: HTFJ-01_001 SERIES")
        print("="*100)
        
        # 获取所有HTFJ文件
        dat_files = self.get_htfj_files()
        
        if not dat_files:
            print("No HTFJ-01_001 DAT files found!")
            return
        
        # 处理每个文件
        all_results = []
        successful_files = []
        failed_files = []
        
        start_time = time.time()
        
        for i, dat_file in enumerate(dat_files):
            print(f"\n{'='*60}")
            print(f"Processing file {i+1}/{len(dat_files)}: {dat_file.name}")
            print(f"{'='*60}")
            
            result = self.process_single_file(dat_file)
            all_results.append(result)
            
            if result['status'] == 'success':
                successful_files.append(result['file_stem'])
            else:
                failed_files.append(result['file_stem'])
        
        # 生成汇总报告
        total_time = time.time() - start_time
        self.generate_summary_report(all_results, successful_files, failed_files, total_time)
        
        print("\n" + "="*100)
        print("BATCH PROCESSING COMPLETED!")
        print(f"Total files: {len(dat_files)}")
        print(f"Successful: {len(successful_files)}")
        print(f"Failed: {len(failed_files)}")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Results saved to: {self.output_base_dir}")
        print("="*100)
    
    def generate_summary_report(self, all_results: List[Dict], successful_files: List[str], 
                               failed_files: List[str], total_time: float):
        """生成汇总报告"""
        summary_file = self.output_base_dir / "BATCH_SUMMARY_REPORT.md"
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("# HTFJ-01_001 Batch Processing Summary Report\n\n")
            f.write(f"**Processing Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Total Files:** {len(all_results)}\n")
            f.write(f"**Successful:** {len(successful_files)}\n")
            f.write(f"**Failed:** {len(failed_files)}\n")
            f.write(f"**Total Processing Time:** {total_time:.2f} seconds\n\n")
            
            if failed_files:
                f.write("## Failed Files\n\n")
                for file in failed_files:
                    f.write(f"- {file}\n")
                f.write("\n")
            
            f.write("## Processing Summary\n\n")
            f.write("| File | Status | Processing Time (s) | Output Directory |\n")
            f.write("|------|--------|-------------------|------------------|\n")
            
            for result in all_results:
                status = "✅ Success" if result['status'] == 'success' else "❌ Failed"
                output_dir = result.get('output_dir', 'N/A')
                f.write(f"| {result['file_stem']} | {status} | {result['processing_time']:.2f} | {output_dir} |\n")
            
            # 添加平均指标（仅成功的文件）
            successful_results = [r for r in all_results if r['status'] == 'success']
            if successful_results:
                f.write("\n## Average Performance Metrics\n\n")
                
                # 计算平均指标
                avg_metrics = {}
                for result in successful_results:
                    eval_report = result.get('evaluation_report', {})
                    metrics = eval_report.get('evaluation_metrics', {})
                    for ratio_key, metric_data in metrics.items():
                        if ratio_key not in avg_metrics:
                            avg_metrics[ratio_key] = []
                        avg_metrics[ratio_key].append(metric_data)
                
                f.write("| Ratio | Avg RMSE | Avg MAE | Avg PSNR |\n")
                f.write("|-------|----------|---------|----------|\n")
                
                for ratio_key, metrics_list in avg_metrics.items():
                    if metrics_list:
                        avg_rmse = np.mean([m['rmse'] for m in metrics_list])
                        avg_mae = np.mean([m['mae'] for m in metrics_list])
                        avg_psnr = np.mean([m['psnr'] for m in metrics_list if np.isfinite(m['psnr'])])
                        
                        f.write(f"| {ratio_key} | {avg_rmse:.6f} | {avg_mae:.6f} | {avg_psnr:.2f} |\n")
        
        print(f"Summary report saved to: {summary_file}")


def main():
    """主函数"""
    try:
        print("Starting batch processing...")
        processor = BatchHTFJProcessor()
        processor.run_batch_processing()
        print("Batch processing completed successfully!")
    except Exception as e:
        print(f"Error in main: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()