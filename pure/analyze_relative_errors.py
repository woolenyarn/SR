"""
简化版物理量相对误差分析
专注于计算节点物理量相对误差和空间分布分析
"""

import os
import numpy as np
from pathlib import Path
import re
import json
import time


class SimplePLTReader:
    """简化的PLT文件读取器"""
    
    def read_plt_file(self, file_path: str):
        """读取PLT文件，返回节点坐标和特征"""
        print(f"    Reading: {os.path.basename(file_path)}")
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # 找到节点数量
        num_nodes = 0
        for line in lines:
            if 'Nodes=' in line:
                match = re.search(r'Nodes=(\d+)', line)
                if match:
                    num_nodes = int(match.group(1))
                    break
        
        if num_nodes == 0:
            raise ValueError("Cannot find node count in PLT file")
        
        # 找到数据开始位置
        data_start = 0
        for i, line in enumerate(lines):
            if line.strip().startswith('DT='):
                data_start = i + 1
                break
        
        # 读取节点数据
        nodes = []
        features = []
        
        for i in range(data_start, min(data_start + num_nodes, len(lines))):
            line = lines[i].strip()
            if line:
                try:
                    values = [float(x) for x in line.split()]
                    if len(values) >= 5:  # X, Y, Z, P, T
                        nodes.append([values[0], values[1], values[2]])
                        features.append([values[3], values[4]])  # P, T
                except:
                    continue
        
        return np.array(nodes), np.array(features)


class RelativeErrorAnalyzer:
    """相对误差分析器"""
    
    def __init__(self, results_dir="batch_htfj_01_001_results"):
        self.results_dir = Path(results_dir)
        self.plt_reader = SimplePLTReader()
    
    def calculate_relative_error(self, original, predicted):
        """计算相对误差：|predicted - original| / (|original| + 1e-10)"""
        epsilon = 1e-10
        return np.abs(predicted - original) / (np.abs(original) + epsilon)
    
    def analyze_spatial_regions(self, nodes, relative_errors):
        """分析不同空间区域的误差"""
        x_coords = nodes[:, 0]
        y_coords = nodes[:, 1]
        z_coords = nodes[:, 2]
        
        # 计算坐标范围
        x_min, x_max = x_coords.min(), x_coords.max()
        y_min, y_max = y_coords.min(), y_coords.max()
        z_min, z_max = z_coords.min(), z_coords.max()
        
        x_range = x_max - x_min
        y_range = y_max - y_min
        z_range = z_max - z_min
        
        # 定义区域
        regions = {
            'leading_edge': x_coords < (x_min + 0.1 * x_range),
            'trailing_edge': x_coords > (x_max - 0.1 * x_range),
            'wing_root': np.abs(y_coords) < (0.2 * y_range),
            'wing_tip': np.abs(y_coords) > (y_max - 0.2 * y_range),
            'upper_surface': z_coords > (z_min + 0.5 * z_range),
            'lower_surface': z_coords <= (z_min + 0.5 * z_range)
        }
        
        region_stats = {}
        for region_name, mask in regions.items():
            if np.any(mask):
                region_pressure_errors = relative_errors[mask, 0]
                region_temperature_errors = relative_errors[mask, 1]
                
                region_stats[region_name] = {
                    'node_count': int(np.sum(mask)),
                    'pressure_mean': float(np.mean(region_pressure_errors)),
                    'pressure_max': float(np.max(region_pressure_errors)),
                    'pressure_std': float(np.std(region_pressure_errors)),
                    'temperature_mean': float(np.mean(region_temperature_errors)),
                    'temperature_max': float(np.max(region_temperature_errors)),
                    'temperature_std': float(np.std(region_temperature_errors))
                }
        
        return region_stats
    
    def find_max_error_points(self, nodes, relative_errors, top_n=5):
        """找出误差最大的点"""
        pressure_errors = relative_errors[:, 0]
        temperature_errors = relative_errors[:, 1]
        
        # 压力误差最大的点
        pressure_max_indices = np.argsort(pressure_errors)[-top_n:][::-1]
        pressure_max_points = []
        
        for idx in pressure_max_indices:
            pressure_max_points.append({
                'node_index': int(idx),
                'x': float(nodes[idx, 0]),
                'y': float(nodes[idx, 1]),
                'z': float(nodes[idx, 2]),
                'pressure_error': float(pressure_errors[idx]),
                'temperature_error': float(temperature_errors[idx])
            })
        
        # 温度误差最大的点
        temperature_max_indices = np.argsort(temperature_errors)[-top_n:][::-1]
        temperature_max_points = []
        
        for idx in temperature_max_indices:
            temperature_max_points.append({
                'node_index': int(idx),
                'x': float(nodes[idx, 0]),
                'y': float(nodes[idx, 1]),
                'z': float(nodes[idx, 2]),
                'pressure_error': float(pressure_errors[idx]),
                'temperature_error': float(temperature_errors[idx])
            })
        
        return {
            'pressure_max_points': pressure_max_points,
            'temperature_max_points': temperature_max_points
        }
    
    def analyze_single_case(self, case_dir):
        """分析单个案例"""
        case_name = case_dir.name
        print(f"Analyzing case: {case_name}")
        
        # 读取原始HR数据
        original_hr_file = case_dir / "01_original_hr.plt"
        if not original_hr_file.exists():
            print(f"  Warning: Original HR file not found")
            return None
        
        try:
            original_nodes, original_features = self.plt_reader.read_plt_file(str(original_hr_file))
            
            case_results = {
                'case_name': case_name,
                'node_count': len(original_nodes),
                'ratios': {}
            }
            
            # 分析每个下采样比例
            for ratio in [0.3, 0.5, 0.7]:
                print(f"  Processing ratio {ratio}")
                
                generated_hr_file = case_dir / f"04_generated_hr_from_r{ratio:.1f}.plt"
                
                if generated_hr_file.exists():
                    try:
                        generated_nodes, generated_features = self.plt_reader.read_plt_file(str(generated_hr_file))
                        
                        # 确保节点数量匹配
                        if len(generated_features) != len(original_features):
                            print(f"    Warning: Node count mismatch for ratio {ratio}")
                            continue
                        
                        # 计算相对误差
                        relative_errors = self.calculate_relative_error(original_features, generated_features)
                        
                        # 基本统计
                        pressure_mean_error = float(np.mean(relative_errors[:, 0]))
                        pressure_max_error = float(np.max(relative_errors[:, 0]))
                        temperature_mean_error = float(np.mean(relative_errors[:, 1]))
                        temperature_max_error = float(np.max(relative_errors[:, 1]))
                        
                        # 空间分布分析
                        spatial_stats = self.analyze_spatial_regions(original_nodes, relative_errors)
                        
                        # 最大误差点
                        max_error_points = self.find_max_error_points(original_nodes, relative_errors)
                        
                        case_results['ratios'][f'ratio_{ratio:.1f}'] = {
                            'pressure_mean_error': pressure_mean_error,
                            'pressure_max_error': pressure_max_error,
                            'temperature_mean_error': temperature_mean_error,
                            'temperature_max_error': temperature_max_error,
                            'spatial_distribution': spatial_stats,
                            'max_error_points': max_error_points
                        }
                        
                        print(f"    Pressure: mean={pressure_mean_error:.4f}, max={pressure_max_error:.4f}")
                        print(f"    Temperature: mean={temperature_mean_error:.4f}, max={temperature_max_error:.4f}")
                        
                    except Exception as e:
                        print(f"    Error processing ratio {ratio}: {e}")
                else:
                    print(f"    Generated HR file not found for ratio {ratio}")
            
            return case_results
            
        except Exception as e:
            print(f"  Error processing case: {e}")
            return None
    
    def generate_summary_report(self, all_results):
        """生成汇总报告"""
        report_lines = []
        
        report_lines.append("# 物理量相对误差分析报告")
        report_lines.append("")
        report_lines.append(f"**分析时间:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"**分析案例数:** {len(all_results)}")
        report_lines.append("")
        
        # 按比例统计
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            ratio_name = ratio.replace('ratio_', '')
            
            pressure_means = []
            pressure_maxs = []
            temperature_means = []
            temperature_maxs = []
            
            for case_name, case_data in all_results.items():
                if ratio in case_data['ratios']:
                    ratio_data = case_data['ratios'][ratio]
                    pressure_means.append(ratio_data['pressure_mean_error'])
                    pressure_maxs.append(ratio_data['pressure_max_error'])
                    temperature_means.append(ratio_data['temperature_mean_error'])
                    temperature_maxs.append(ratio_data['temperature_max_error'])
            
            if pressure_means:
                report_lines.append(f"## 下采样比例 {ratio_name}")
                report_lines.append("")
                report_lines.append(f"- **压力相对误差:**")
                report_lines.append(f"  - 平均: {np.mean(pressure_means):.4f} ± {np.std(pressure_means):.4f}")
                report_lines.append(f"  - 最大: {np.mean(pressure_maxs):.4f} ± {np.std(pressure_maxs):.4f}")
                report_lines.append(f"- **温度相对误差:**")
                report_lines.append(f"  - 平均: {np.mean(temperature_means):.4f} ± {np.std(temperature_means):.4f}")
                report_lines.append(f"  - 最大: {np.mean(temperature_maxs):.4f} ± {np.std(temperature_maxs):.4f}")
                report_lines.append("")
        
        # 空间分布分析
        report_lines.append("## 飞行器不同位置误差分析")
        report_lines.append("")
        
        region_names = ['leading_edge', 'trailing_edge', 'wing_root', 'wing_tip', 'upper_surface', 'lower_surface']
        region_display = {
            'leading_edge': '前缘',
            'trailing_edge': '后缘',
            'wing_root': '翼根',
            'wing_tip': '翼尖',
            'upper_surface': '上表面',
            'lower_surface': '下表面'
        }
        
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            ratio_name = ratio.replace('ratio_', '')
            report_lines.append(f"### 比例 {ratio_name} - 各区域压力相对误差")
            report_lines.append("")
            
            for region_name in region_names:
                region_errors = []
                for case_name, case_data in all_results.items():
                    if ratio in case_data['ratios']:
                        spatial_data = case_data['ratios'][ratio]['spatial_distribution']
                        if region_name in spatial_data:
                            region_errors.append(spatial_data[region_name]['pressure_mean'])
                
                if region_errors:
                    display_name = region_display.get(region_name, region_name)
                    report_lines.append(f"- **{display_name}:** {np.mean(region_errors):.4f} ± {np.std(region_errors):.4f}")
            
            report_lines.append("")
        
        # 最大误差点分析
        report_lines.append("## 最大误差点分析")
        report_lines.append("")
        
        for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
            ratio_name = ratio.replace('ratio_', '')
            report_lines.append(f"### 比例 {ratio_name} - 压力误差最大点")
            report_lines.append("")
            
            all_max_points = []
            for case_name, case_data in all_results.items():
                if ratio in case_data['ratios']:
                    max_points = case_data['ratios'][ratio]['max_error_points']['pressure_max_points']
                    for point in max_points[:2]:  # 取前2个
                        point['case_name'] = case_name
                        all_max_points.append(point)
            
            # 按误差排序
            all_max_points.sort(key=lambda x: x['pressure_error'], reverse=True)
            
            for i, point in enumerate(all_max_points[:5]):  # 显示前5个
                case_short = point['case_name'].replace('HTFJ-01_001_', '')
                report_lines.append(f"{i+1}. **{case_short}** - 坐标({point['x']:.3f}, {point['y']:.3f}, {point['z']:.3f}) - 误差: {point['pressure_error']:.4f}")
            
            report_lines.append("")
        
        return "\n".join(report_lines)
    
    def run_analysis(self):
        """运行分析"""
        print("="*60)
        print("物理量相对误差分析")
        print("="*60)
        
        # 获取所有案例目录
        case_dirs = [d for d in self.results_dir.iterdir() 
                    if d.is_dir() and d.name.startswith('HTFJ')]
        case_dirs.sort()
        
        print(f"Found {len(case_dirs)} cases")
        
        all_results = {}
        successful_cases = 0
        
        for case_dir in case_dirs:
            result = self.analyze_single_case(case_dir)
            if result:
                all_results[result['case_name']] = result
                successful_cases += 1
        
        print(f"\nSuccessfully analyzed {successful_cases} cases")
        
        if all_results:
            # 生成报告
            report = self.generate_summary_report(all_results)
            
            # 保存结果
            results_file = self.results_dir / "relative_error_analysis.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            
            report_file = self.results_dir / "RELATIVE_ERROR_REPORT.md"
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report)
            
            print(f"\nResults saved to: {results_file}")
            print(f"Report saved to: {report_file}")
            
            # 打印关键统计
            print("\n" + "="*60)
            print("关键统计信息")
            print("="*60)
            
            for ratio in ['ratio_0.3', 'ratio_0.5', 'ratio_0.7']:
                ratio_name = ratio.replace('ratio_', '')
                pressure_means = []
                
                for case_data in all_results.values():
                    if ratio in case_data['ratios']:
                        pressure_means.append(case_data['ratios'][ratio]['pressure_mean_error'])
                
                if pressure_means:
                    print(f"比例 {ratio_name}: 平均压力相对误差 = {np.mean(pressure_means):.4f}")
        
        return all_results


def main():
    """主函数"""
    analyzer = RelativeErrorAnalyzer()
    results = analyzer.run_analysis()
    return results


if __name__ == "__main__":
    main()