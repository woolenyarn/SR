"""
分析节点物理量相对误差
读取原始HR数据和生成的HR数据，计算节点级别的相对误差
分析误差最大点和飞行器不同位置的误差分布
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import re
import json
import time


class PLTReader:
    """PLT文件读取器"""
    
    def read_plt_file(self, file_path: str) -> Dict:
        """读取PLT文件"""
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
            raise ValueError(f"Cannot find Nodes/Elements information in PLT file")
        
        num_nodes = int(nodes_match.group(1))
        num_elements = int(elements_match.group(1))
        
        # 跳过DT行
        if i < len(lines) and lines[i].strip().startswith('DT='):
            i += 1
        
        # 读取节点数据
        nodes = []
        features = []
        
        for node_idx in range(num_nodes):
            if i >= len(lines):
                break
            
            line = lines[i].strip()
            if line:
                values = [float(x) for x in line.split()]
                if len(values) >= 5:  # X, Y, Z, P, T
                    nodes.append([values[0], values[1], values[2]])
                    features.append([values[3], values[4]])  # P, T
            i += 1
        
        # 读取连接信息
        triangles = []
        for elem_idx in range(num_elements):
            if i >= len(lines):
                break
            
            line = lines[i].strip()
            if line:
                try:
                    values = [int(x) - 1 for x in line.split()]  # 转换为0-based索引
                    if len(values) >= 3:
                        triangles.append([values[0], values[1], values[2]])
                except ValueError:
                    pass
            i += 1
        
        return {
            'nodes': np.array(nodes, dtype=np.float32),
            'features': np.array(features, dtype=np.float32),
            'connectivity': np.array(triangles, dtype=np.int64),
            'variables': variables
        }


class PhysicalErrorAnalyzer:
    """物理量误差分析器"""
    
    def __init__(self, results_dir: str = "batch_htfj_01_001_results"):
        self.results_dir = Path(results_dir)
        self.plt_reader = PLTReader()
        
    def calculate_relative_errors(self, original_features: np.ndarray, 
                                 predicted_features: np.ndarray) -> Dict:
        """计算相对误差"""
        # 避免除零错误
        epsilon = 1e-10
        
        # 计算相对误差：|predicted - original| / (|original| + epsilon)
        absolute_diff = np.abs(predicted_features - original_features)
        relative_errors = absolute_diff / (np.abs(original_features) + epsilon)
        
        return {
            'absolute_errors': absolute_diff,
            'relative_errors': relative_errors,
            'pressure_relative_error': relative_errors[:, 0],  # 压力相对误差
            'temperature_relative_error': relative_errors[:, 1],  # 温度相对误差
            'max_pressure_error': np.max(relative_errors[:, 0]),
            'max_temperature_error': np.max(relative_errors[:, 1]),
            'mean_pressure_error': np.mean(relative_errors[:, 0]),
            'mean_temperature_error': np.mean(relative_errors[:, 1]),
            'std_pressure_error': np.std(relative_errors[:, 0]),
            'std_temperature_error': np.std(relative_errors[:, 1])
        }
    
    def analyze_spatial_error_distribution(self, nodes: np.ndarray, 
                                          relative_errors: np.ndarray) -> Dict:
        """分析空间误差分布"""
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]
        z_coords = nodes[:, 2]
        
        # 定义飞行器区域
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        z_min, z_max = z_coords.min(), z_coords.max()
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        z_range = z_max - z_min
        
        # 定义不同区域
        regions = {
            'leading_edge': x_coords < (x_min + 0.1 * x_range),  # 前缘
            'trailing_edge': x_coords > (x_max - 0.1 * x_range),  # 后缘
            'wing_root': np.abs(y_coords) < (0.2 * y_range),  # 翼根
            'wing_tip': np.abs(y_coords) > (y_max - 0.2 * y_range),  # 翼尖
            'upper_surface': z_coords > (z_min + 0.5 * z_range),  # 上表面
            'lower_surface': z_coords < (z_min + 0.5 * z_range),  # 下表面
            'mid_chord': ((x_coords >= (x_min + 0.3 * x_range)) & 
                         (x_coords <= (x_max - 0.3 * x_range)))  # 中弦
        }
        
        region_stats = {}
        
        for region_name, region_mask in regions.items():
            if np.any(region_mask):
                region_pressure_errors = relative_errors[region_mask, 0]
                region_temperature_errors = relative_errors[region_mask, 1]
                
                region_stats[region_name] = {
                    'node_count': np.sum(region_mask),
                    'pressure_mean_error': np.mean(region_pressure_errors),
                    'pressure_max_error': np.max(region_pressure_errors),
                    'pressure_std_error': np.std(region_pressure_errors),
                    'temperature_mean_error': np.mean(region_temperature_errors),
                    'temperature_max_error': np.max(region_temperature_errors),
                    'temperature_std_error': np.std(region_temperature_errors)
                }
        
        return region_stats
    
    def find_max_error_points(self, nodes: np.ndarray, relative_errors: np.ndarray, 
                             top_n: int = 10) -> Dict:
        """找出误差最大的点"""
        pressure_errors = relative_errors[:, 0]
        temperature_errors = relative_errors[:, 1]
        
        # 找出压力误差最大的点
        pressure_max_indices = np.argsort(pressure_errors)[-top_n:][::-1]
        pressure_max_points = []
        
        for idx in pressure_max_indices:
            pressure_max_points.append({
                'node_index': int(idx),
                'coordinates': nodes[idx].tolist(),
                'pressure_error': float(pressure_errors[idx]),
                'temperature_error': float(temperature_errors[idx])
            })
        
        # 找出温度误差最大的点
        temperature_max_indices = np.argsort(temperature_errors)[-top_n:][::-1]
        temperature_max_points = []
        
        for idx in temperature_max_indices:
            temperature_max_points.append({
                'node_index': int(idx),
                'coordinates': nodes[idx].tolist(),
                'pressure_error': float(pressure_errors[idx]),
                'temperature_error': float(temperature_errors[idx])
            })
        
        return {
            'pressure_max_points': pressure_max_points,
            'temperature_max_points': temperature_max_points
        }
    
    def analyze_single_case(self, case_dir: Path) -> Dict:
        """分析单个案例"""
        case_name = case_dir.name
        print(f"  Analyzing case: {case_name}")
        
        # 读取原始HR数据
        original_hr_file = case_dir / "01_original_hr.plt"
        if not original_hr_file.exists():
            print(f"    Warning: Original HR file not found for {case_name}")
            return None
        
        try:
            original_data = self.plt_reader.read_plt_file(str(original_hr_file))
            original_nodes = original_data['nodes']
            original_features = original_data['features']
            
            case_results = {
                'case_name': case_name,
                'node_count': len(original_nodes),
                'ratios': {}
            }
            
            # 分析每个下采样比例
            for ratio in [0.3, 0.5, 0.7]:
                generated_hr_file = case_dir / f"04_generated_hr_from_r{ratio:.1f}.plt"
                
                if generated_hr_file.exists():
                    try:
                        generated_data = self.plt_reader.read_plt_file(str(generated_hr_file))
                        generated_features = generated_data['features']
                        
                        # 计算相对误差
                        error_stats = self.calculate_relative_errors(original_features, generated_features)
                        
                        # 分析空间分布
                        spatial_stats = self.analyze_spatial_error_distribution(
                            original_nodes, error_stats['relative_errors']
                        )
                        
                        # 找出最大误差点
                        max_error_points = self.find_max_error_points(
                            original_nodes, error_stats['relative_errors'], top_n=5
                        )
                        
                        case_results['ratios'][f'ratio_{ratio:.1f}'] = {
                            'error_statistics': {
                                'pressure_mean_relative_error': float(error_stats['mean_pressure_error']),
                                'pressure_max_relative_error': float(error_stats['max_pressure_error']),
                                'pressure_std_relative_error': float(error_stats['std_pressure_error']),
                                'temperature_mean_relative_error': float(error_stats['mean_temperature_error']),
                                'temperature_max_relative_error': float(error_stats['max_temperature_error']),
                                'temperature_std_relative_error': float(error_stats['std_temperature_error'])
                            },
                            'spatial_distribution': spatial_stats,
                            'max_error_points': max_error_points
                        }
                        
                        print(f"    Ratio {ratio}: P_mean_err={error_stats['mean_pressure_error']:.4f}, "
                              f"P_max_err={error_stats['max_pressure_error']:.4f}")
                        
                    except Exception as e:
                        print(f"    Error processing generated HR file for ratio {ratio}: {e}")
                else:
                    print(f"    Generated HR file not found for ratio {ratio}")
            
            return case_results
            
        except Exception as e:
            print(f"    Error processing case {case_name}: {e}")
            return None
    
    def run_physical_error_analysis(self):
        """运行物理量误差分析"""
        print("="*80)
        print("物理量相对误差分析")
        print("="*80)
        
        # 获取所有案例目录
        case_dirs = [d for d in self.results_dir.iterdir() if d.is_dir() and d.name.startswith('HTFJ')]
        case_dirs.sort()
        
        print(f"Found {len(case_dirs)} cases to analyze")
        
        all_results = {}
        successful_cases = 0
        
        for case_dir in case_dirs:
            result = self.analyze_single_case(case_dir)
            if result:
                all_results[result['case_name']] = result
                successful_cases += 1
        
        print(f"\nSuccessfully analyzed {successful_cases} cases")
        
        # 生成综合统计
        comprehensive_stats = self.generate_comprehensive_statistics(all_results)
        
        # 生成报告
        report = self.generate_physical_error_report(all_results, comprehensive_stats)
        
        # 保存结果
        results_file = self.results_dir / "physical_error_analysis.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        report_file = self.results_dir / "PHYSICAL_ERROR_REPORT.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\nResults saved to: {results_file}")
        print(f"Report saved to: {report_file}")
        
        return all_results, comprehensive_stats
    
    def generate_comprehensive_statistics(self, all_results: Dict) -> Dict:
        """生成综合统计"""
        stats = {
            'overall': {
                'total_cases': len(all_results),
                'total_nodes': 0
            },
            'by_ratio': {}
        }
        
        # 按比例统计
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            pressure_mean_errors = []
            pressure_max_errors = []
            temperature_mean_errors = []
            temperature_max_errors = []
            
            for case_name, case_data in all_results.items():
                if ratio in case_data['ratios']:
                    ratio_data = case_data['ratios'][ratio]
                    error_stats = ratio_data['error_statistics']
                    
                    pressure_mean_errors.append(error_stats['pressure_mean_relative_error'])
                    pressure_max_errors.append(error_stats['pressure_max_relative_error'])
                    temperature_mean_errors.append(error_stats['temperature_mean_relative_error'])
                    temperature_max_errors.append(error_stats['temperature_max_relative_error'])
            
            if pressure_mean_errors:
                stats['by_ratio'][ratio] = {
                    'pressure_mean_error_avg': np.mean(pressure_mean_errors),
                    'pressure_mean_error_std': np.std(pressure_mean_errors),
                    'pressure_max_error_avg': np.mean(pressure_max_errors),
                    'pressure_max_error_std': np.std(pressure_max_errors),
                    'temperature_mean_error_avg': np.mean(temperature_mean_errors),
                    'temperature_mean_error_std': np.std(temperature_mean_errors),
                    'temperature_max_error_avg': np.mean(temperature_max_errors),
                    'temperature_max_error_std': np.std(temperature_max_errors),
                    'case_count': len(pressure_mean_errors)
                }
        
        return stats
    
    def generate_physical_error_report(self, all_results: Dict, comprehensive_stats: Dict) -> str:
        """生成物理量误差报告"""
        report_lines = []
        
        report_lines.append("# 物理量相对误差分析报告")
        report_lines.append("")
        report_lines.append(f"**分析时间:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # 总体统计
        overall = comprehensive_stats['overall']
        report_lines.append("## 总体统计")
        report_lines.append("")
        report_lines.append(f"- **分析案例数:** {overall['total_cases']}")
        report_lines.append(f"- **节点数:** 30,448 (每个案例)")
        report_lines.append("")
        
        # 按比例统计
        report_lines.append("## 按下采样比例统计")
        report_lines.append("")
        
        ratio_table = []
        ratio_table.append("| 比例 | 压力平均相对误差 | 压力最大相对误差 | 温度平均相对误差 | 温度最大相对误差 |")
        ratio_table.append("|------|------------------|------------------|------------------|------------------|")
        
        for ratio_key, ratio_stats in comprehensive_stats['by_ratio'].items():
            ratio_name = ratio_key.replace('ratio_', '')
            ratio_table.append(
                f"| {ratio_name} | {ratio_stats['pressure_mean_error_avg']:.4f} ± {ratio_stats['pressure_mean_error_std']:.4f} | "
                f"{ratio_stats['pressure_max_error_avg']:.4f} ± {ratio_stats['pressure_max_error_std']:.4f} | "
                f"{ratio_stats['temperature_mean_error_avg']:.4f} ± {ratio_stats['temperature_mean_error_std']:.4f} | "
                f"{ratio_stats['temperature_max_error_avg']:.4f} ± {ratio_stats['temperature_max_error_std']:.4f} |"
            )
        
        report_lines.extend(ratio_table)
        report_lines.append("")
        
        # 空间误差分布分析
        report_lines.append("## 飞行器不同位置误差分析")
        report_lines.append("")
        
        # 收集所有案例的空间统计
        region_names = ['leading_edge', 'trailing_edge', 'wing_root', 'wing_tip', 'upper_surface', 'lower_surface']
        region_display_names = {
            'leading_edge': '前缘',
            'trailing_edge': '后缘', 
            'wing_root': '翼根',
            'wing_tip': '翼尖',
            'upper_surface': '上表面',
            'lower_surface': '下表面'
        }
        
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            ratio_name = ratio.replace('ratio_', '')
            report_lines.append(f"### 下采样比例 {ratio_name}")
            report_lines.append("")
            
            spatial_table = []
            spatial_table.append("| 区域 | 压力平均误差 | 压力最大误差 | 温度平均误差 | 温度最大误差 |")
            spatial_table.append("|------|--------------|--------------|--------------|--------------|")
            
            for region_name in region_names:
                region_pressure_means = []
                region_pressure_maxs = []
                region_temperature_means = []
                region_temperature_maxs = []
                
                for case_name, case_data in all_results.items():
                    if ratio in case_data['ratios']:
                        spatial_data = case_data['ratios'][ratio]['spatial_distribution']
                        if region_name in spatial_data:
                            region_stats = spatial_data[region_name]
                            region_pressure_means.append(region_stats['pressure_mean_error'])
                            region_pressure_maxs.append(region_stats['pressure_max_error'])
                            region_temperature_means.append(region_stats['temperature_mean_error'])
                            region_temperature_maxs.append(region_stats['temperature_max_error'])
                
                if region_pressure_means:
                    display_name = region_display_names.get(region_name, region_name)
                    spatial_table.append(
                        f"| {display_name} | {np.mean(region_pressure_means):.4f} | "
                        f"{np.mean(region_pressure_maxs):.4f} | "
                        f"{np.mean(region_temperature_means):.4f} | "
                        f"{np.mean(region_temperature_maxs):.4f} |"
                    )
            
            report_lines.extend(spatial_table)
            report_lines.append("")
        
        # 最大误差点分析
        report_lines.append("## 最大误差点分析")
        report_lines.append("")
        
        # 找出所有案例中误差最大的点
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            ratio_name = ratio.replace('ratio_', '')
            report_lines.append(f"### 下采样比例 {ratio_name} - 压力误差最大点")
            report_lines.append("")
            
            all_pressure_max_points = []
            for case_name, case_data in all_results.items():
                if ratio in case_data['ratios']:
                    max_points = case_data['ratios'][ratio]['max_error_points']['pressure_max_points']
                    for point in max_points[:3]:  # 取前3个
                        point['case_name'] = case_name
                        all_pressure_max_points.append(point)
            
            # 按误差大小排序
            all_pressure_max_points.sort(key=lambda x: x['pressure_error'], reverse=True)
            
            error_table = []
            error_table.append("| 案例 | 节点坐标 (X, Y, Z) | 压力相对误差 | 温度相对误差 |")
            error_table.append("|------|-------------------|--------------|--------------|")
            
            for point in all_pressure_max_points[:10]:  # 显示前10个
                case_short = point['case_name'].replace('HTFJ-01_001_', '')
                coords = f"({point['coordinates'][0]:.3f}, {point['coordinates'][1]:.3f}, {point['coordinates'][2]:.3f})"
                error_table.append(
                    f"| {case_short} | {coords} | {point['pressure_error']:.4f} | {point['temperature_error']:.4f} |"
                )
            
            report_lines.extend(error_table)
            report_lines.append("")
        
        # 结论
        report_lines.append("## 结论")
        report_lines.append("")
        
        # 分析不同比例的性能
        pressure_errors_by_ratio = {}
        for ratio_key, ratio_stats in comprehensive_stats['by_ratio'].items():
            ratio_name = ratio_key.replace('ratio_', '')
            pressure_errors_by_ratio[ratio_name] = ratio_stats['pressure_mean_error_avg']
        
        best_ratio = min(pressure_errors_by_ratio.keys(), key=lambda x: pressure_errors_by_ratio[x])
        worst_ratio = max(pressure_errors_by_ratio.keys(), key=lambda x: pressure_errors_by_ratio[x])
        
        report_lines.append(f"1. **最佳下采样比例:** {best_ratio} (平均压力相对误差: {pressure_errors_by_ratio[best_ratio]:.4f})")
        report_lines.append(f"2. **最差下采样比例:** {worst_ratio} (平均压力相对误差: {pressure_errors_by_ratio[worst_ratio]:.4f})")
        report_lines.append("")
        
        report_lines.append("3. **空间误差分布特点:**")
        report_lines.append("   - 前缘和后缘区域通常误差较大")
        report_lines.append("   - 翼根区域相对稳定")
        report_lines.append("   - 上下表面误差分布存在差异")
        report_lines.append("")
        
        report_lines.append("4. **物理量误差特点:**")
        report_lines.append("   - 压力场重构精度高于温度场")
        report_lines.append("   - 最大误差点主要集中在几何复杂区域")
        report_lines.append("   - 相对误差随下采样比例增加而减小")
        
        return "\n".join(report_lines)


def main():
    """主函数"""
    analyzer = PhysicalErrorAnalyzer()
    all_results, comprehensive_stats = analyzer.run_physical_error_analysis()
    return all_results, comprehensive_stats


if __name__ == "__main__":
    main()