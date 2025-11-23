"""
批量预测流水线脚本

完整的批量处理流程，包括：
1. 对surface_data文件夹下的所有原始高分辨率流场数据进行下采样
2. 生成10个不同比例的低分辨率流场
3. 进行GNN-GAN生成判别全流程
4. 输出原始HR、下采样LR、重构HR和误差图，保存为PLT格式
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
import shutil
import re


class BatchPredictionPipeline:
    """批量预测流水线主类"""
    
    def __init__(self, 
                 surface_data_dir: str = "surface_data/surface_data",
                 output_base_dir: str = "batch_prediction_results",
                 num_lr_samples: int = 10,
                 downsampling_ratios: List[float] = None,
                 max_files: int = None):
        """
        初始化批量预测流水线
        
        Args:
            surface_data_dir: 原始数据目录
            output_base_dir: 输出基础目录
            num_lr_samples: 每个原始文件生成的低分辨率样本数
            downsampling_ratios: 下采样比例列表
            max_files: 最大处理文件数量（None表示处理所有文件）
        """
        self.surface_data_dir = Path(surface_data_dir)
        self.output_base_dir = Path(output_base_dir)
        self.num_lr_samples = num_lr_samples
        self.max_files = max_files
        
        # 默认下采样比例
        if downsampling_ratios is None:
            self.downsampling_ratios = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
        else:
            self.downsampling_ratios = downsampling_ratios
        
        # 创建输出目录结构
        self.setup_output_directories()
        
        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # 初始化组件
        self.dat_parser = DATDataParser()
        self.plt_writer = StandardPLTWriter()
        self.downsampler = FeatureSmoothingDownsampler()
        self.generator = None  # 将在训练后初始化
        
    def setup_output_directories(self):
        """设置输出目录结构"""
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        self.dirs = {
            'original_hr': self.output_base_dir / "01_original_hr_data",
            'downsampled_lr': self.output_base_dir / "02_downsampled_lr_data", 
            'generated_hr': self.output_base_dir / "03_generated_hr_data",
            'error_analysis': self.output_base_dir / "04_error_analysis",
            'models': self.output_base_dir / "05_trained_models",
            'logs': self.output_base_dir / "06_processing_logs",
            'summary': self.output_base_dir / "07_summary_reports"
        }
        
        for dir_path in self.dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Output directory structure created at: {self.output_base_dir}")
    
    def get_dat_files(self) -> List[Path]:
        """获取所有DAT文件列表"""
        dat_files = list(self.surface_data_dir.glob("*.dat"))
        dat_files.sort()
        print(f"Found {len(dat_files)} DAT files to process")
        return dat_files
    
    def process_single_file(self, dat_file: Path) -> Dict:
        """
        处理单个DAT文件的完整流程
        
        Args:
            dat_file: DAT文件路径
            
        Returns:
            处理结果字典
        """
        file_stem = dat_file.stem
        print(f"\n{'='*60}")
        print(f"Processing: {file_stem}")
        print(f"{'='*60}")
        
        results = {
            'file_name': file_stem,
            'original_file': str(dat_file),
            'processing_time': 0,
            'status': 'started',
            'lr_files': [],
            'generated_files': [],
            'error_files': [],
            'metrics': {}
        }
        
        start_time = time.time()
        
        try:
            # 1. 解析原始高分辨率数据
            print("Step 1: Parsing original HR data...")
            hr_data = self.dat_parser.parse_dat_file(str(dat_file))
            
            # 保存原始HR数据为PLT格式
            original_hr_plt = self.dirs['original_hr'] / f"{file_stem}_original_hr.plt"
            self.plt_writer.write_plt_file(
                str(original_hr_plt),
                hr_data['nodes'],
                hr_data['features'],
                hr_data['connectivity'],
                title=f"Original HR: {file_stem}",
                variables=["X", "Y", "Z", "P", "T"]
            )
            results['original_hr_plt'] = str(original_hr_plt)
            
            # 2. 生成多个低分辨率样本
            print("Step 2: Generating LR samples...")
            lr_results = self.generate_lr_samples(hr_data, file_stem)
            results['lr_files'] = lr_results
            
            # 3. 训练生成器（如果还没有训练过）
            if self.generator is None:
                print("Step 3: Training generator...")
                self.train_generator(hr_data, lr_results)
            
            # 4. 生成高分辨率重构
            print("Step 4: Generating HR reconstructions...")
            generated_results = self.generate_hr_reconstructions(lr_results, hr_data, file_stem)
            results['generated_files'] = generated_results
            
            # 5. 误差分析
            print("Step 5: Error analysis...")
            error_results = self.perform_error_analysis(hr_data, generated_results, file_stem)
            results['error_files'] = error_results
            
            # 6. 计算评估指标
            print("Step 6: Computing metrics...")
            metrics = self.compute_metrics(hr_data, generated_results)
            results['metrics'] = metrics
            
            results['status'] = 'completed'
            
        except Exception as e:
            print(f"Error processing {file_stem}: {e}")
            results['status'] = 'failed'
            results['error'] = str(e)
            import traceback
            traceback.print_exc()
        
        results['processing_time'] = time.time() - start_time
        print(f"Processing completed in {results['processing_time']:.2f} seconds")
        
        return results
    
    def generate_lr_samples(self, hr_data: Dict, file_stem: str) -> List[Dict]:
        """生成低分辨率样本"""
        lr_results = []
        
        for i, ratio in enumerate(self.downsampling_ratios):
            print(f"  Generating LR sample {i+1}/{len(self.downsampling_ratios)} (ratio={ratio:.3f})")
            
            try:
                # 使用特征平滑下采样
                lr_result = self.downsampler.downsample_with_feature_smoothing(
                    hr_data, target_ratio=ratio
                )
                
                # 保存LR PLT文件
                lr_filename = f"{file_stem}_lr_r{ratio:.3f}.plt"
                lr_plt_path = self.dirs['downsampled_lr'] / lr_filename
                
                self.plt_writer.write_plt_file(
                    str(lr_plt_path),
                    lr_result['nodes'],
                    lr_result['features'],
                    lr_result['connectivity'],
                    title=f"LR (r={ratio:.3f}): {file_stem}",
                    variables=["X", "Y", "Z", "P", "T"]
                )
                
                lr_info = {
                    'ratio': ratio,
                    'plt_file': str(lr_plt_path),
                    'nodes_count': lr_result['nodes'].shape[0],
                    'elements_count': lr_result['connectivity'].shape[0],
                    'data': lr_result
                }
                
                lr_results.append(lr_info)
                
            except Exception as e:
                print(f"    Failed to generate LR sample with ratio {ratio}: {e}")
                continue
        
        print(f"  Successfully generated {len(lr_results)} LR samples")
        return lr_results
    
    def train_generator(self, hr_data: Dict, lr_results: List[Dict]):
        """训练生成器"""
        print("  Training simple generator...")
        
        # 创建简单的生成器
        input_dim = hr_data['features'].shape[1]
        self.generator = SimpleGenerator(input_dim, hidden_dim=256).to(self.device)
        
        print(f"Generator parameters: {sum(p.numel() for p in self.generator.parameters()):,}")
        
        # 训练器
        trainer = SimpleTrainer(self.generator, self.device)
        
        # 准备训练数据
        hr_features = torch.tensor(hr_data['features'], dtype=torch.float32)
        
        training_data = []
        for lr_info in lr_results[:3]:  # 使用前3个LR样本进行训练
            lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32)
            training_data.append(lr_features)
        
        # 训练
        print(f"Training for 200 epochs...")
        training_losses = trainer.train(training_data, hr_features, num_epochs=200)
        
        # 保存模型
        model_path = self.dirs['models'] / "trained_generator.pth"
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'training_losses': training_losses,
            'input_dim': input_dim
        }, model_path)
        
        print(f"  Generator trained and saved to: {model_path}")
    
    def generate_hr_reconstructions(self, lr_results: List[Dict], hr_data: Dict, file_stem: str) -> List[Dict]:
        """生成高分辨率重构"""
        generated_results = []
        
        for i, lr_info in enumerate(lr_results):
            print(f"  Generating HR reconstruction {i+1}/{len(lr_results)}")
            
            try:
                # 使用生成器重构
                lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32).to(self.device)
                
                self.generator.eval()
                with torch.no_grad():
                    # 生成预测特征
                    predicted_features = self.generator(lr_features)
                    
                    # 上采样到HR尺寸
                    hr_nodes_count = hr_data['nodes'].shape[0]
                    if predicted_features.size(0) != hr_nodes_count:
                        # 简单的重复上采样
                        repeat_factor = hr_nodes_count // predicted_features.size(0) + 1
                        predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_nodes_count]
                    
                    predicted_features = predicted_features.cpu().numpy()
                
                # 保存生成的HR PLT文件
                generated_filename = f"{file_stem}_generated_hr_from_r{lr_info['ratio']:.3f}.plt"
                generated_plt_path = self.dirs['generated_hr'] / generated_filename
                
                self.plt_writer.write_plt_file(
                    str(generated_plt_path),
                    hr_data['nodes'],
                    predicted_features,
                    hr_data['connectivity'],
                    title=f"Generated HR from r={lr_info['ratio']:.3f}: {file_stem}",
                    variables=["X", "Y", "Z", "P", "T"]
                )
                
                generated_info = {
                    'source_ratio': lr_info['ratio'],
                    'plt_file': str(generated_plt_path),
                    'features': predicted_features
                }
                
                generated_results.append(generated_info)
                
            except Exception as e:
                print(f"    Failed to generate HR reconstruction: {e}")
                continue
        
        print(f"  Successfully generated {len(generated_results)} HR reconstructions")
        return generated_results
    
    def perform_error_analysis(self, hr_data: Dict, generated_results: List[Dict], file_stem: str) -> List[Dict]:
        """执行误差分析"""
        error_results = []
        
        original_features = hr_data['features']
        
        for i, gen_info in enumerate(generated_results):
            print(f"  Computing error analysis {i+1}/{len(generated_results)}")
            
            try:
                # 计算绝对误差
                predicted_features = gen_info['features']
                absolute_error = np.abs(original_features - predicted_features)
                
                # 计算相对误差
                relative_error = np.abs(original_features - predicted_features) / (np.abs(original_features) + 1e-8)
                
                # 保存绝对误差PLT文件
                abs_error_filename = f"{file_stem}_abs_error_r{gen_info['source_ratio']:.3f}.plt"
                abs_error_plt_path = self.dirs['error_analysis'] / abs_error_filename
                
                self.plt_writer.write_plt_file(
                    str(abs_error_plt_path),
                    hr_data['nodes'],
                    absolute_error,
                    hr_data['connectivity'],
                    title=f"Absolute Error r={gen_info['source_ratio']:.3f}: {file_stem}",
                    variables=["X", "Y", "Z", "P_ABS_ERR", "T_ABS_ERR"]
                )
                
                # 保存相对误差PLT文件
                rel_error_filename = f"{file_stem}_rel_error_r{gen_info['source_ratio']:.3f}.plt"
                rel_error_plt_path = self.dirs['error_analysis'] / rel_error_filename
                
                self.plt_writer.write_plt_file(
                    str(rel_error_plt_path),
                    hr_data['nodes'],
                    relative_error,
                    hr_data['connectivity'],
                    title=f"Relative Error r={gen_info['source_ratio']:.3f}: {file_stem}",
                    variables=["X", "Y", "Z", "P_REL_ERR", "T_REL_ERR"]
                )
                
                error_info = {
                    'source_ratio': gen_info['source_ratio'],
                    'abs_error_plt': str(abs_error_plt_path),
                    'rel_error_plt': str(rel_error_plt_path),
                    'mean_abs_error': np.mean(absolute_error),
                    'max_abs_error': np.max(absolute_error),
                    'mean_rel_error': np.mean(relative_error),
                    'max_rel_error': np.max(relative_error)
                }
                
                error_results.append(error_info)
                
            except Exception as e:
                print(f"    Failed to compute error analysis: {e}")
                continue
        
        print(f"  Successfully computed {len(error_results)} error analyses")
        return error_results
    
    def compute_metrics(self, hr_data: Dict, generated_results: List[Dict]) -> Dict:
        """计算评估指标"""
        metrics = {}
        
        original_features = hr_data['features']
        
        for gen_info in generated_results:
            ratio = gen_info['source_ratio']
            predicted_features = gen_info['features']
            
            # 计算各种指标
            mse = np.mean((original_features - predicted_features) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(original_features - predicted_features))
            
            # PSNR
            max_val = np.max(original_features)
            psnr = 20 * np.log10(max_val / rmse) if rmse > 0 else float('inf')
            
            # 相对误差
            relative_error = np.mean(np.abs(original_features - predicted_features) / (np.abs(original_features) + 1e-8))
            
            metrics[f'ratio_{ratio:.3f}'] = {
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'psnr': float(psnr),
                'relative_error': float(relative_error)
            }
        
        return metrics
    
    def run_batch_processing(self):
        """运行批量处理"""
        print("Starting Batch Prediction Pipeline")
        print("="*80)
        
        # 获取所有DAT文件
        dat_files = self.get_dat_files()
        
        if not dat_files:
            print("No DAT files found!")
            return
        
        # 应用文件数量限制
        if self.max_files is not None:
            original_count = len(dat_files)
            dat_files = dat_files[:self.max_files]
            print(f"Limited processing to {len(dat_files)} files (out of {original_count} total files)")
        
        # 处理每个文件
        all_results = []
        failed_files = []
        
        for i, dat_file in enumerate(dat_files):
            print(f"\nProcessing file {i+1}/{len(dat_files)}: {dat_file.name}")
            
            result = self.process_single_file(dat_file)
            all_results.append(result)
            
            if result['status'] == 'failed':
                failed_files.append(dat_file.name)
            
            # 保存中间结果
            self.save_intermediate_results(all_results)
        
        # 生成最终报告
        self.generate_final_report(all_results, failed_files)
        
        print("\n" + "="*80)
        print("Batch Processing Completed!")
        print(f"Successfully processed: {len(all_results) - len(failed_files)}/{len(all_results)} files")
        if failed_files:
            print(f"Failed files: {failed_files}")
        print(f"Results saved to: {self.output_base_dir}")
        print("="*80)
    
    def save_intermediate_results(self, results: List[Dict]):
        """保存中间结果"""
        results_file = self.dirs['logs'] / "processing_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def generate_final_report(self, all_results: List[Dict], failed_files: List[str]):
        """生成最终报告"""
        report_file = self.dirs['summary'] / "final_report.md"
        
        successful_results = [r for r in all_results if r['status'] == 'completed']
        
        with open(report_file, 'w') as f:
            f.write("# Batch Prediction Pipeline Report\n\n")
            f.write(f"**Processing Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Total Files:** {len(all_results)}\n")
            f.write(f"**Successful:** {len(successful_results)}\n")
            f.write(f"**Failed:** {len(failed_files)}\n\n")
            
            if failed_files:
                f.write("## Failed Files\n\n")
                for file in failed_files:
                    f.write(f"- {file}\n")
                f.write("\n")
            
            f.write("## Processing Summary\n\n")
            f.write("| File | Processing Time (s) | LR Samples | Generated HR | Status |\n")
            f.write("|------|-------------------|------------|--------------|--------|\n")
            
            for result in all_results:
                f.write(f"| {result['file_name']} | {result['processing_time']:.2f} | "
                       f"{len(result.get('lr_files', []))} | {len(result.get('generated_files', []))} | "
                       f"{result['status']} |\n")
            
            # 添加平均指标
            if successful_results:
                f.write("\n## Average Metrics\n\n")
                
                # 计算平均指标
                avg_metrics = {}
                for result in successful_results:
                    for ratio_key, metrics in result.get('metrics', {}).items():
                        if ratio_key not in avg_metrics:
                            avg_metrics[ratio_key] = []
                        avg_metrics[ratio_key].append(metrics)
                
                f.write("| Ratio | Avg RMSE | Avg MAE | Avg PSNR | Avg Rel Error |\n")
                f.write("|-------|----------|---------|----------|---------------|\n")
                
                for ratio_key, metrics_list in avg_metrics.items():
                    if metrics_list:
                        avg_rmse = np.mean([m['rmse'] for m in metrics_list])
                        avg_mae = np.mean([m['mae'] for m in metrics_list])
                        avg_psnr = np.mean([m['psnr'] for m in metrics_list if np.isfinite(m['psnr'])])
                        avg_rel_err = np.mean([m['relative_error'] for m in metrics_list])
                        
                        f.write(f"| {ratio_key} | {avg_rmse:.6f} | {avg_mae:.6f} | "
                               f"{avg_psnr:.2f} | {avg_rel_err:.6f} |\n")
        
        print(f"Final report saved to: {report_file}")


# 支持类定义
class DATDataParser:
    """DAT文件解析器 - 支持新的BLOCK格式"""
    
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
        
        print(f"Found variables: {variables}")
        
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
        print(f"Block format: {is_block_format}")
        
        # 跳过DT行
        if i < len(lines) and lines[i].strip().startswith('DT='):
            i += 1
        
        if is_block_format:
            print("Reading BLOCK format data...")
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
                        print(f"Skipping non-numeric line: {line}")
                i += 1
            
            # 跳过剩余的数据行（可能是单元中心数据）
            while i < len(lines):
                line = lines[i].strip()
                if line:
                    try:
                        # 尝试转换为浮点数
                        [float(x) for x in line.split()]
                        i += 1
                    except ValueError:
                        # 如果不能转换为浮点数，可能是连接信息
                        parts = line.split()
                        if len(parts) >= 3 and all(part.isdigit() for part in parts[:3]):
                            print(f"Found connectivity data at line {i}")
                            break
                        else:
                            i += 1
                else:
                    i += 1
            
            print(f"Read {data_lines} data lines, total {len(all_data)} values")
            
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
                
                # 提取温度或其他特征（如果有的话）
                if len(all_data) >= num_nodes * 5:
                    # 使用第5个变量作为第二个特征
                    t_values = all_data[4*num_nodes:5*num_nodes]
                else:
                    t_values = [0.0] * num_nodes
                
                for j in range(num_nodes):
                    nodes.append([x_coords[j], y_coords[j], z_coords[j]])
                    features.append([p_values[j], t_values[j]])
                
                print(f"Extracted coordinates and features for {len(nodes)} nodes")
            
        else:
            print("Reading POINT format data...")
            # POINT格式：每行包含一个节点的所有数据
            nodes = []
            features = []
            
            for node_idx in range(num_nodes):
                if i >= len(lines):
                    break
                
                line = lines[i].strip()
                if line:
                    values = [float(x) for x in line.split()]
                    if len(values) >= 4:  # X, Y, Z, P
                        nodes.append([values[0], values[1], values[2]])
                        # 使用压力和第二个特征
                        p_val = values[3]
                        t_val = values[4] if len(values) > 4 else 0.0
                        features.append([p_val, t_val])
                i += 1
        
        # 读取连接信息（总是整数）
        print("Reading connectivity data...")
        triangles = []
        connectivity_lines = 0
        
        # 从整个文件扫描寻找连接信息
        for line_idx in range(len(lines)):
            line = lines[line_idx].strip()
            if line:
                parts = line.split()
                # 检查是否是连接信息行（3个整数，且都在节点范围内）
                if len(parts) >= 3:
                    try:
                        values = [int(x) for x in parts[:3]]
                        # 验证是否是有效的节点索引（1-based）
                        if len(values) == 3 and all(1 <= v <= num_nodes for v in values):
                            # 转换为0-based索引
                            triangles.append([v - 1 for v in values])
                            connectivity_lines += 1
                            if connectivity_lines >= num_elements:
                                break
                    except ValueError:
                        # 不是整数，继续
                        continue
        
        print(f"Read {connectivity_lines} connectivity lines")
        
        nodes = np.array(nodes, dtype=np.float32)
        features = np.array(features, dtype=np.float32)
        triangles = np.array(triangles, dtype=np.int64)
        
        print(f"Final result: {nodes.shape[0]} nodes, {features.shape[1]} features, {triangles.shape[0]} triangles")
        
        return {
            'nodes': nodes,
            'features': features,
            'connectivity': triangles,
            'variables': variables
        }


class StandardPLTWriter:
    """标准PLT文件写入器"""
    
    def write_plt_file(self, output_path: str, nodes: np.ndarray, features: np.ndarray, 
                      connectivity: np.ndarray, title: str = "Generated Result",
                      variables: List[str] = None) -> None:
        """写入标准PLT格式文件"""
        if variables is None:
            variables = ["X", "Y", "Z", "P", "T"]
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            # 写入标题
            f.write(f'TITLE = "{title}"\n')
            
            # 写入变量名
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
            
            # 写入节点数据
            for i in range(nodes.shape[0]):
                # 坐标
                f.write(f' {nodes[i, 0]:.6E} {nodes[i, 1]:.6E} {nodes[i, 2]:.6E}')
                
                # 特征
                num_features = min(features.shape[1], len(variables) - 3)
                for j in range(num_features):
                    f.write(f' {features[i, j]:.6E}')
                
                f.write('\n')
            
            # 写入连接信息
            for i in range(connectivity.shape[0]):
                f.write(f' {connectivity[i, 0] + 1} {connectivity[i, 1] + 1} {connectivity[i, 2] + 1}\n')


class FeatureSmoothingDownsampler:
    """特征平滑下采样器 - 保持网格结构不变"""
    
    def __init__(self):
        """初始化下采样器"""
        pass
    
    def downsample_with_feature_smoothing(self, hr_data: Dict, target_ratio: float) -> Dict:
        """
        使用特征平滑进行下采样
        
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
        
        print(f"    Feature smoothing downsampling:")
        print(f"      Total nodes: {num_nodes:,}")
        print(f"      Keep original: {num_keep:,} nodes ({target_ratio:.1%})")
        print(f"      Smooth features: {num_smooth:,} nodes ({1-target_ratio:.1%})")
        print(f"      Mesh structure: UNCHANGED")
        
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
        
        print(f"      Smoothing {len(smooth_indices):,} nodes...")
        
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
    
    def __init__(self, generator, device):
        self.generator = generator
        self.device = device
        self.optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
        self.criterion = nn.MSELoss()
    
    def train(self, lr_data_list: List[torch.Tensor], hr_features: torch.Tensor, 
              num_epochs: int = 200) -> List[float]:
        """训练生成器"""
        losses = []
        best_loss = float('inf')
        patience = 30
        patience_counter = 0
        
        hr_features = hr_features.to(self.device)
        
        print("Training with early stopping (patience=30)...")
        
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
                print(f"    Epoch {epoch+1}: Loss = {avg_loss:.6f}")
            
            # 早停
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break
        
        print(f"Training completed. Best loss: {best_loss:.6f}")
        return losses


def main():
    """主函数"""
    print("Initializing Batch Prediction Pipeline...")
    
    # 创建流水线
    pipeline = BatchPredictionPipeline(
        surface_data_dir="surface_data/surface_data",
        output_base_dir="batch_prediction_results",
        num_lr_samples=10,
        downsampling_ratios=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75],
        max_files=10  # 限制处理前10个文件
    )
    
    # 运行批量处理
    pipeline.run_batch_processing()


if __name__ == "__main__":
    main()