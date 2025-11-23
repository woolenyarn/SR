"""
定量评估指标实现

该模块实现了流场超分辨率重构的各种评估指标，包括：
1. RMSE、MAE、PSNR计算函数
2. 物理一致性指标(散度、涡量误差)
3. 频谱保真度评估工具
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, degree
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import math

try:
    from ..models.physics_discriminator import PhysicsCalculator
    from ..models.spectral_discriminator import SpectralFeatureExtractor
except ImportError:
    # 用于直接运行测试
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from models.physics_discriminator import PhysicsCalculator
    from models.spectral_discriminator import SpectralFeatureExtractor


class ReconstructionMetrics:
    """重构质量评估指标"""
    
    @staticmethod
    def rmse(pred: torch.Tensor, target: torch.Tensor, 
             mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算均方根误差 (Root Mean Square Error)
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            mask: 掩码 [N] (可选)
            
        Returns:
            RMSE值
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
        
        mse = torch.mean((pred - target) ** 2)
        rmse = torch.sqrt(mse)
        return rmse
    
    @staticmethod
    def mae(pred: torch.Tensor, target: torch.Tensor,
            mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算平均绝对误差 (Mean Absolute Error)
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            mask: 掩码 [N] (可选)
            
        Returns:
            MAE值
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
        
        mae = torch.mean(torch.abs(pred - target))
        return mae
    
    @staticmethod
    def mse(pred: torch.Tensor, target: torch.Tensor,
            mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算均方误差 (Mean Square Error)
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            mask: 掩码 [N] (可选)
            
        Returns:
            MSE值
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
        
        mse = torch.mean((pred - target) ** 2)
        return mse
    
    @staticmethod
    def psnr(pred: torch.Tensor, target: torch.Tensor,
             max_val: Optional[float] = None,
             mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算峰值信噪比 (Peak Signal-to-Noise Ratio)
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            max_val: 最大值，如果为None则自动计算
            mask: 掩码 [N] (可选)
            
        Returns:
            PSNR值 (dB)
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
        
        mse = torch.mean((pred - target) ** 2)
        
        if max_val is None:
            max_val = torch.max(target).item()
        
        if mse == 0:
            return torch.tensor(float('inf'))
        
        psnr = 20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)
        return psnr
    
    @staticmethod
    def ssim(pred: torch.Tensor, target: torch.Tensor,
             window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
        """
        计算结构相似性指数 (Structural Similarity Index)
        简化版本，适用于流场数据
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            window_size: 窗口大小
            sigma: 高斯核标准差
            
        Returns:
            SSIM值
        """
        # 计算均值
        mu_pred = torch.mean(pred)
        mu_target = torch.mean(target)
        
        # 计算方差和协方差
        var_pred = torch.var(pred)
        var_target = torch.var(target)
        cov = torch.mean((pred - mu_pred) * (target - mu_target))
        
        # SSIM常数
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        # 计算SSIM
        numerator = (2 * mu_pred * mu_target + c1) * (2 * cov + c2)
        denominator = (mu_pred ** 2 + mu_target ** 2 + c1) * (var_pred + var_target + c2)
        
        ssim = numerator / denominator
        return ssim
    
    @staticmethod
    def relative_error(pred: torch.Tensor, target: torch.Tensor,
                      mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        计算相对误差
        
        Args:
            pred: 预测值 [N, F]
            target: 真实值 [N, F]
            mask: 掩码 [N] (可选)
            
        Returns:
            相对误差
        """
        if mask is not None:
            pred = pred[mask]
            target = target[mask]
        
        # 避免除零
        target_norm = torch.norm(target)
        if target_norm == 0:
            return torch.norm(pred)
        
        relative_err = torch.norm(pred - target) / target_norm
        return relative_err


class PhysicsConsistencyMetrics:
    """物理一致性评估指标"""
    
    def __init__(self, viscosity: float = 1e-3, density: float = 1.0):
        """
        初始化物理一致性指标
        
        Args:
            viscosity: 动力粘度
            density: 流体密度
        """
        self.physics_calculator = PhysicsCalculator(viscosity, density)
    
    def divergence_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算散度误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            散度误差指标字典
        """
        # 计算散度
        pred_div = self.physics_calculator.compute_divergence(pred_graph)
        target_div = self.physics_calculator.compute_divergence(target_graph)
        
        # 计算各种误差指标
        div_rmse = ReconstructionMetrics.rmse(pred_div, target_div)
        div_mae = ReconstructionMetrics.mae(pred_div, target_div)
        div_l2_norm = torch.norm(pred_div - target_div, p=2)
        div_relative_error = ReconstructionMetrics.relative_error(pred_div, target_div)
        
        # 散度的物理约束（不可压缩流体散度应为0）
        pred_div_constraint = torch.norm(pred_div, p=2)
        target_div_constraint = torch.norm(target_div, p=2)
        
        return {
            'divergence_rmse': div_rmse,
            'divergence_mae': div_mae,
            'divergence_l2_norm': div_l2_norm,
            'divergence_relative_error': div_relative_error,
            'pred_divergence_constraint': pred_div_constraint,
            'target_divergence_constraint': target_div_constraint
        }
    
    def vorticity_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算涡量误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            涡量误差指标字典
        """
        # 计算涡量
        pred_vort = self.physics_calculator.compute_vorticity(pred_graph)
        target_vort = self.physics_calculator.compute_vorticity(target_graph)
        
        # 计算各种误差指标
        vort_rmse = ReconstructionMetrics.rmse(pred_vort, target_vort)
        vort_mae = ReconstructionMetrics.mae(pred_vort, target_vort)
        vort_l2_norm = torch.norm(pred_vort - target_vort, p=2)
        vort_relative_error = ReconstructionMetrics.relative_error(pred_vort, target_vort)
        
        # 涡量统计
        pred_vort_mean = torch.mean(pred_vort)
        target_vort_mean = torch.mean(target_vort)
        pred_vort_std = torch.std(pred_vort)
        target_vort_std = torch.std(target_vort)
        
        return {
            'vorticity_rmse': vort_rmse,
            'vorticity_mae': vort_mae,
            'vorticity_l2_norm': vort_l2_norm,
            'vorticity_relative_error': vort_relative_error,
            'pred_vorticity_mean': pred_vort_mean,
            'target_vorticity_mean': target_vort_mean,
            'pred_vorticity_std': pred_vort_std,
            'target_vorticity_std': target_vort_std
        }
    
    def nse_residual_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算Navier-Stokes方程残差误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            NSE残差误差指标字典
        """
        # 计算NSE残差
        pred_nse = self.physics_calculator.compute_nse_residual(pred_graph)
        target_nse = self.physics_calculator.compute_nse_residual(target_graph)
        
        # 计算各种误差指标
        nse_rmse = ReconstructionMetrics.rmse(pred_nse, target_nse)
        nse_mae = ReconstructionMetrics.mae(pred_nse, target_nse)
        nse_l2_norm = torch.norm(pred_nse - target_nse, p=2)
        nse_relative_error = ReconstructionMetrics.relative_error(pred_nse, target_nse)
        
        # NSE残差统计
        pred_nse_mean = torch.mean(pred_nse)
        target_nse_mean = torch.mean(target_nse)
        
        return {
            'nse_residual_rmse': nse_rmse,
            'nse_residual_mae': nse_mae,
            'nse_residual_l2_norm': nse_l2_norm,
            'nse_residual_relative_error': nse_relative_error,
            'pred_nse_residual_mean': pred_nse_mean,
            'target_nse_residual_mean': target_nse_mean
        }
    
    def velocity_field_metrics(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算速度场相关指标
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            速度场指标字典
        """
        # 假设前3个特征是速度分量
        pred_vel = pred_graph.x[:, :3] if pred_graph.x.size(1) >= 3 else pred_graph.x
        target_vel = target_graph.x[:, :3] if target_graph.x.size(1) >= 3 else target_graph.x
        
        # 速度大小
        pred_vel_mag = torch.norm(pred_vel, dim=1)
        target_vel_mag = torch.norm(target_vel, dim=1)
        
        # 速度方向（单位向量）
        pred_vel_dir = F.normalize(pred_vel, dim=1)
        target_vel_dir = F.normalize(target_vel, dim=1)
        
        # 速度大小误差
        vel_mag_rmse = ReconstructionMetrics.rmse(pred_vel_mag, target_vel_mag)
        vel_mag_mae = ReconstructionMetrics.mae(pred_vel_mag, target_vel_mag)
        
        # 速度方向误差（余弦相似度）
        cos_sim = torch.sum(pred_vel_dir * target_vel_dir, dim=1)
        angle_error = torch.acos(torch.clamp(cos_sim, -1, 1))  # 角度误差
        mean_angle_error = torch.mean(angle_error)
        
        # 速度分量误差
        vel_component_rmse = ReconstructionMetrics.rmse(pred_vel, target_vel)
        vel_component_mae = ReconstructionMetrics.mae(pred_vel, target_vel)
        
        return {
            'velocity_magnitude_rmse': vel_mag_rmse,
            'velocity_magnitude_mae': vel_mag_mae,
            'velocity_component_rmse': vel_component_rmse,
            'velocity_component_mae': vel_component_mae,
            'velocity_angle_error_mean': mean_angle_error,
            'velocity_angle_error_std': torch.std(angle_error)
        }


class SpectralFidelityMetrics:
    """频谱保真度评估指标"""
    
    def __init__(self, max_eigenvals: int = 50, num_filters: int = 10):
        """
        初始化频谱保真度指标
        
        Args:
            max_eigenvals: 最大特征值数量
            num_filters: 滤波器数量
        """
        self.spectral_extractor = SpectralFeatureExtractor(max_eigenvals, num_filters)
    
    def spectral_density_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算谱密度误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            谱密度误差指标字典
        """
        # 提取谱特征
        pred_spectral = self.spectral_extractor.extract_spectral_features(pred_graph)
        target_spectral = self.spectral_extractor.extract_spectral_features(target_graph)
        
        # 谱密度误差
        density_mse = F.mse_loss(pred_spectral['spectral_density'], 
                                target_spectral['spectral_density'])
        density_mae = F.l1_loss(pred_spectral['spectral_density'], 
                               target_spectral['spectral_density'])
        
        # KL散度（用于分布比较）
        pred_density_norm = F.softmax(pred_spectral['spectral_density'], dim=0)
        target_density_norm = F.softmax(target_spectral['spectral_density'], dim=0)
        kl_div = F.kl_div(pred_density_norm.log(), target_density_norm, reduction='sum')
        
        return {
            'spectral_density_mse': density_mse,
            'spectral_density_mae': density_mae,
            'spectral_density_kl_div': kl_div
        }
    
    def filter_response_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算滤波器响应误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            滤波器响应误差指标字典
        """
        # 提取谱特征
        pred_spectral = self.spectral_extractor.extract_spectral_features(pred_graph)
        target_spectral = self.spectral_extractor.extract_spectral_features(target_graph)
        
        # 滤波器响应误差
        response_mse = F.mse_loss(pred_spectral['filter_responses'], 
                                 target_spectral['filter_responses'])
        response_mae = F.l1_loss(pred_spectral['filter_responses'], 
                                target_spectral['filter_responses'])
        
        # 相关系数
        pred_flat = pred_spectral['filter_responses'].flatten()
        target_flat = target_spectral['filter_responses'].flatten()
        correlation = torch.corrcoef(torch.stack([pred_flat, target_flat]))[0, 1]
        
        return {
            'filter_response_mse': response_mse,
            'filter_response_mae': response_mae,
            'filter_response_correlation': correlation
        }
    
    def spectral_energy_error(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        计算谱能量误差
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            谱能量误差指标字典
        """
        # 提取谱特征
        pred_spectral = self.spectral_extractor.extract_spectral_features(pred_graph)
        target_spectral = self.spectral_extractor.extract_spectral_features(target_graph)
        
        # 谱能量误差
        energy_error = torch.abs(pred_spectral['spectral_energy'] - 
                                target_spectral['spectral_energy'])
        energy_relative_error = energy_error / (target_spectral['spectral_energy'] + 1e-8)
        
        # 谱间隙误差
        gap_error = torch.abs(pred_spectral['spectral_gap'] - 
                             target_spectral['spectral_gap'])
        
        return {
            'spectral_energy_error': energy_error,
            'spectral_energy_relative_error': energy_relative_error,
            'spectral_gap_error': gap_error
        }


class ComprehensiveEvaluator:
    """综合评估器"""
    
    def __init__(self, viscosity: float = 1e-3, density: float = 1.0,
                 max_eigenvals: int = 50, num_filters: int = 10):
        """
        初始化综合评估器
        
        Args:
            viscosity: 动力粘度
            density: 流体密度
            max_eigenvals: 最大特征值数量
            num_filters: 滤波器数量
        """
        self.reconstruction_metrics = ReconstructionMetrics()
        self.physics_metrics = PhysicsConsistencyMetrics(viscosity, density)
        self.spectral_metrics = SpectralFidelityMetrics(max_eigenvals, num_filters)
    
    def evaluate(self, pred_graph: Data, target_graph: Data) -> Dict[str, torch.Tensor]:
        """
        综合评估
        
        Args:
            pred_graph: 预测图数据
            target_graph: 真实图数据
            
        Returns:
            完整的评估指标字典
        """
        results = {}
        
        # 重构质量指标
        results['rmse'] = self.reconstruction_metrics.rmse(pred_graph.x, target_graph.x)
        results['mae'] = self.reconstruction_metrics.mae(pred_graph.x, target_graph.x)
        results['mse'] = self.reconstruction_metrics.mse(pred_graph.x, target_graph.x)
        results['psnr'] = self.reconstruction_metrics.psnr(pred_graph.x, target_graph.x)
        results['ssim'] = self.reconstruction_metrics.ssim(pred_graph.x, target_graph.x)
        results['relative_error'] = self.reconstruction_metrics.relative_error(pred_graph.x, target_graph.x)
        
        # 物理一致性指标
        try:
            div_metrics = self.physics_metrics.divergence_error(pred_graph, target_graph)
            results.update(div_metrics)
            
            vort_metrics = self.physics_metrics.vorticity_error(pred_graph, target_graph)
            results.update(vort_metrics)
            
            nse_metrics = self.physics_metrics.nse_residual_error(pred_graph, target_graph)
            results.update(nse_metrics)
            
            vel_metrics = self.physics_metrics.velocity_field_metrics(pred_graph, target_graph)
            results.update(vel_metrics)
        except Exception as e:
            print(f"Warning: Physics metrics computation failed: {e}")
        
        # 频谱保真度指标
        try:
            density_metrics = self.spectral_metrics.spectral_density_error(pred_graph, target_graph)
            results.update(density_metrics)
            
            response_metrics = self.spectral_metrics.filter_response_error(pred_graph, target_graph)
            results.update(response_metrics)
            
            energy_metrics = self.spectral_metrics.spectral_energy_error(pred_graph, target_graph)
            results.update(energy_metrics)
        except Exception as e:
            print(f"Warning: Spectral metrics computation failed: {e}")
        
        return results
    
    def evaluate_batch(self, pred_graphs: List[Data], target_graphs: List[Data]) -> Dict[str, torch.Tensor]:
        """
        批量评估
        
        Args:
            pred_graphs: 预测图数据列表
            target_graphs: 真实图数据列表
            
        Returns:
            平均评估指标字典
        """
        batch_results = []
        
        for pred_graph, target_graph in zip(pred_graphs, target_graphs):
            result = self.evaluate(pred_graph, target_graph)
            batch_results.append(result)
        
        # 计算平均值
        avg_results = {}
        if batch_results:
            for key in batch_results[0].keys():
                values = [result[key] for result in batch_results if key in result]
                if values:
                    avg_results[key] = torch.mean(torch.stack(values))
        
        return avg_results


if __name__ == "__main__":
    # 测试代码
    print("Testing Evaluation Metrics...")
    
    # 创建测试数据
    num_nodes = 100
    input_dim = 4
    
    # 创建测试图
    x_pred = torch.randn(num_nodes, input_dim)
    x_target = torch.randn(num_nodes, input_dim)
    
    edge_list = []
    for i in range(num_nodes - 1):
        edge_list.append([i, i + 1])
        edge_list.append([i + 1, i])
    
    edge_index = torch.tensor(edge_list).T
    
    pred_graph = Data(x=x_pred, edge_index=edge_index)
    target_graph = Data(x=x_target, edge_index=edge_index)
    
    # 测试重构指标
    print("Testing reconstruction metrics...")
    rmse = ReconstructionMetrics.rmse(x_pred, x_target)
    mae = ReconstructionMetrics.mae(x_pred, x_target)
    psnr = ReconstructionMetrics.psnr(x_pred, x_target)
    ssim = ReconstructionMetrics.ssim(x_pred, x_target)
    
    print(f"RMSE: {rmse.item():.4f}")
    print(f"MAE: {mae.item():.4f}")
    print(f"PSNR: {psnr.item():.4f} dB")
    print(f"SSIM: {ssim.item():.4f}")
    
    # 测试综合评估器
    print("\nTesting comprehensive evaluator...")
    evaluator = ComprehensiveEvaluator()
    
    results = evaluator.evaluate(pred_graph, target_graph)
    
    print("Evaluation results:")
    for key, value in results.items():
        if torch.is_tensor(value):
            print(f"  {key}: {value.item():.6f}")
    
    # 测试批量评估
    print("\nTesting batch evaluation...")
    pred_graphs = [pred_graph, pred_graph]
    target_graphs = [target_graph, target_graph]
    
    batch_results = evaluator.evaluate_batch(pred_graphs, target_graphs)
    
    print("Batch evaluation results:")
    for key, value in batch_results.items():
        if torch.is_tensor(value):
            print(f"  {key}: {value.item():.6f}")
    
    print("✓ Evaluation Metrics test completed successfully!")