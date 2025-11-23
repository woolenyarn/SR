"""
测试单个DAT文件处理的脚本
用于验证新DAT文件格式的解析和处理流程
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import re
from typing import List, Dict, Tuple, Optional


class NewDATDataParser:
    """新的DAT文件解析器 - 支持新格式"""
    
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
        
        print(f"Zone info: {zone_info}")
        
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
            print(f"DT line: {lines[i].strip()}")
            i += 1
        
        # 读取数据
        if is_block_format:
            print("Reading BLOCK format data...")
            # BLOCK格式：每个变量的所有值连续存储
            all_data = []
            
            # 计算需要读取的数据行数
            # 前4个变量是节点数据：X, Y, Z, P
            expected_values = num_nodes * 4
            
            # 读取数值数据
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
            
            # 计算期望的数据量
            # 前3个变量是节点数据：X, Y, Z (每个有num_nodes个值)
            # 后面的变量可能是单元中心数据
            expected_node_data = num_nodes * 3  # X, Y, Z
            print(f"Expected node data: {expected_node_data} values")
            print(f"Remaining data: {len(all_data) - expected_node_data} values")
            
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
        print(f"Reading connectivity data starting from line {i}...")
        triangles = []
        connectivity_lines = 0
        
        # 从文件开始扫描寻找连接信息
        found_first_connectivity = False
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
                            if not found_first_connectivity:
                                print(f"First connectivity line found at line {line_idx}")
                                found_first_connectivity = True
                            # 转换为0-based索引
                            triangles.append([v - 1 for v in values])
                            connectivity_lines += 1
                            if connectivity_lines >= num_elements:
                                break
                    except ValueError:
                        # 不是整数，继续
                        continue
        
        if not found_first_connectivity:
            print("No connectivity lines found! Checking a few sample lines...")
            for line_idx in range(max(0, len(lines)-10), len(lines)):
                print(f"Line {line_idx}: {lines[line_idx].strip()}")
        
        print(f"Read {connectivity_lines} connectivity lines out of {num_elements} expected")
        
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


class SimplePLTWriter:
    """简单的PLT文件写入器"""
    
    def write_plt_file(self, output_path: str, nodes: np.ndarray, features: np.ndarray, 
                      connectivity: np.ndarray, title: str = "Test Result") -> None:
        """写入PLT格式文件"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            # 写入标题
            f.write(f'TITLE = "{title}"\n')
            
            # 写入变量名
            f.write('VARIABLES = "X" "Y" "Z" "P" "T"\n')
            
            # 写入区域信息
            f.write('ZONE T="TEST"\n')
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
        
        print(f"PLT file written successfully: {output_path}")


class SimpleDownsampler:
    """简单的下采样器"""
    
    def downsample(self, hr_data: Dict, target_ratio: float) -> Dict:
        """简单下采样"""
        nodes = hr_data['nodes']
        features = hr_data['features']
        connectivity = hr_data['connectivity']
        
        # 计算目标节点数
        target_nodes = int(nodes.shape[0] * target_ratio)
        
        # 随机选择节点
        np.random.seed(42)
        selected_indices = np.random.choice(nodes.shape[0], target_nodes, replace=False)
        selected_indices.sort()
        
        # 重建连接关系
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_indices)}
        
        new_triangles = []
        for tri in connectivity:
            if all(node in index_map for node in tri):
                new_tri = [index_map[node] for node in tri]
                new_triangles.append(new_tri)
        
        # 如果没有有效三角形，创建简单连接
        if not new_triangles:
            for i in range(0, len(selected_indices)-2, 3):
                if i+2 < len(selected_indices):
                    new_triangles.append([i, i+1, i+2])
        
        return {
            'nodes': nodes[selected_indices],
            'features': features[selected_indices],
            'connectivity': np.array(new_triangles, dtype=np.int64)
        }


def test_single_dat_file():
    """测试单个DAT文件的处理流程"""
    
    # 测试文件路径
    test_file = "surface_data/surface_data/HTFJ-01_001_H10M005_A00000B00000.dat"
    output_dir = "test_single_output"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("Testing Single DAT File Processing")
    print("="*60)
    
    try:
        # 1. 解析DAT文件
        print("\n1. Parsing DAT file...")
        parser = NewDATDataParser()
        hr_data = parser.parse_dat_file(test_file)
        
        # 2. 保存原始HR数据
        print("\n2. Saving original HR data...")
        plt_writer = SimplePLTWriter()
        original_plt = os.path.join(output_dir, "original_hr.plt")
        plt_writer.write_plt_file(
            original_plt,
            hr_data['nodes'],
            hr_data['features'],
            hr_data['connectivity'],
            title="Original HR Data"
        )
        
        # 3. 测试下采样
        print("\n3. Testing downsampling...")
        downsampler = SimpleDownsampler()
        
        for ratio in [0.3, 0.5, 0.7]:
            print(f"  Downsampling with ratio {ratio}...")
            lr_data = downsampler.downsample(hr_data, ratio)
            
            lr_plt = os.path.join(output_dir, f"lr_ratio_{ratio:.1f}.plt")
            plt_writer.write_plt_file(
                lr_plt,
                lr_data['nodes'],
                lr_data['features'],
                lr_data['connectivity'],
                title=f"LR Data (ratio={ratio})"
            )
            
            print(f"    Original: {hr_data['nodes'].shape[0]} nodes")
            print(f"    Downsampled: {lr_data['nodes'].shape[0]} nodes")
            print(f"    Connectivity: {lr_data['connectivity'].shape[0]} triangles")
        
        print("\n" + "="*60)
        print("SUCCESS: Single DAT file processing completed!")
        print(f"Results saved to: {output_dir}")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_single_dat_file()
    if success:
        print("\nTest passed! Ready for batch processing.")
    else:
        print("\nTest failed! Please fix the issues before batch processing.")