# 设计文档

## 概述

本系统设计了一个基于图神经网络(GNN)和生成对抗网络(GAN)的三维飞行器表面流场超分辨率重构框架。系统采用模块化设计，包含数据处理、图构建、下采样、生成器、判别器和训练评估等核心组件。

## 架构

### 系统整体架构

```mermaid
graph TB
    A[PLT数据文件] --> B[数据解析器]
    B --> C[图构建器]
    C --> D[下采样器]
    D --> E[低分辨率图数据集]
    C --> F[高分辨率图数据集]
    
    E --> G[复合生成器]
    G --> H[重构高分辨率图]
    
    H --> I[Patch-Graph判别器]
    H --> J[Spectral判别器] 
    H --> K[Physics判别器]
    F --> I
    F --> J
    F --> K
    
    I --> L[对抗训练模块]
    J --> L
    K --> L
    G --> L
    
    L --> M[训练好的模型]
    M --> N[推理引擎]
    N --> O[超分辨率重构结果]
```

### 核心组件架构

1. **数据处理层**: PLT文件解析、图构建、数据预处理
2. **图学习层**: 下采样算法、图表示学习
3. **生成网络层**: 空间域上采样、谱域重构、混合注意力
4. **判别网络层**: 多尺度判别、物理约束验证
5. **训练优化层**: 对抗训练、损失函数、评估指标

## 组件和接口

### 1. 数据解析器 (DataParser)

**功能**: 解析PLT格式文件，提取节点、连接和物理量信息

**接口**:
```python
class PLTDataParser:
    def parse_plt_file(self, file_path: str) -> Dict[str, Any]
    def extract_nodes(self, data: Dict) -> np.ndarray  # 形状: (N, 3)
    def extract_connectivity(self, data: Dict) -> np.ndarray  # 形状: (E, 2)
    def extract_features(self, data: Dict) -> np.ndarray  # 形状: (N, F)
```

**输入**: PLT文件路径
**输出**: 
- 节点坐标 (X, Y, Z)
- 连接关系 (边列表)
- 物理特征 (压力P, 温度T等)

### 2. 图构建器 (GraphBuilder)

**功能**: 将解析的数据转换为图结构表示

**接口**:
```python
class GraphBuilder:
    def build_graph(self, nodes: np.ndarray, edges: np.ndarray, 
                   features: np.ndarray) -> Data
    def compute_laplacian(self, edge_index: torch.Tensor) -> torch.Tensor
    def compute_spectral_features(self, graph: Data) -> torch.Tensor
```

**数据结构**:
```python
@dataclass
class FluidGraph:
    x: torch.Tensor  # 节点特征 [N, F]
    pos: torch.Tensor  # 节点坐标 [N, 3] 
    edge_index: torch.Tensor  # 边索引 [2, E]
    edge_attr: torch.Tensor  # 边特征 [E, D]
    laplacian: torch.Tensor  # 拉普拉斯矩阵
    eigenvals: torch.Tensor  # 特征值
    eigenvecs: torch.Tensor  # 特征向量
```

### 3. 下采样器 (Downsampler)

**功能**: 生成多分辨率的低分辨率图数据

**接口**:
```python
class MultiScaleDownsampler:
    def topological_downsample(self, graph: Data, ratio: float) -> Data
    def geometric_downsample(self, graph: Data, ratio: float) -> Data  
    def spectral_downsample(self, graph: Data, ratio: float) -> Data
    def generate_multiscale_dataset(self, graph: Data, 
                                  ratios: List[float]) -> List[Data]
```

**下采样策略**:
1. **拓扑下采样**: 基于图池化(Graclus, DiffPool)
2. **几何下采样**: 基于空间距离的FPS采样
3. **谱域下采样**: 保留低频成分的谱滤波

### 4. 复合生成器 (HybridGenerator)

**功能**: 结合空间域和谱域方法的上采样网络

**架构设计**:
```mermaid
graph LR
    A[低分辨率图] --> B[空间域主干网络]
    A --> C[谱域重构分支]
    B --> D[图卷积上采样层]
    C --> E[图傅里叶变换层]
    D --> F[特征融合层]
    E --> F
    F --> G[输出高分辨率图]
```

**接口**:
```python
class HybridGenerator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int)
    def spatial_upsample(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor
    def spectral_reconstruct(self, x: torch.Tensor, eigenvecs: torch.Tensor) -> torch.Tensor
    def forward(self, lr_graph: Data) -> Data
```

**核心组件**:
1. **空间域主干**: GraphSAGE-Upsample + 可学习插值
2. **谱域分支**: 图傅里叶变换 + 频谱重构
3. **混合注意力**: 自适应融合空间和谱域特征

### 5. 多尺度判别器 (MultiScaleDiscriminator)

**功能**: 从多个角度验证生成图的真实性

**架构**:
```python
class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        self.patch_discriminator = PatchGraphDiscriminator()
        self.spectral_discriminator = SpectralDiscriminator() 
        self.physics_discriminator = PhysicsDiscriminator()
    
    def forward(self, hr_graph: Data, lr_graph: Data) -> Dict[str, torch.Tensor]
```

**子判别器设计**:

1. **Patch-Graph判别器**:
   - 采样局部子图patch进行判别
   - 使用共享的小型GNN网络
   - 输出局部真实性概率

2. **Spectral判别器**:
   - 基于Chebyshev多项式近似谱特征
   - 计算多尺度滤波能量统计
   - 验证频域分布真实性

3. **Physics判别器**:
   - 计算物理统计量(散度、涡量、NSE残差)
   - 验证物理一致性
   - 输出物理合理性评分

## 数据模型

### 图数据结构

```python
class FluidGraphData:
    """流场图数据结构"""
    nodes: torch.Tensor  # [N, 3] 节点坐标
    features: torch.Tensor  # [N, F] 节点特征(P, T, 速度等)
    edges: torch.Tensor  # [2, E] 边连接
    edge_weights: torch.Tensor  # [E] 边权重
    
    # 谱域信息
    laplacian_matrix: torch.Tensor  # [N, N] 拉普拉斯矩阵
    eigenvalues: torch.Tensor  # [K] 特征值
    eigenvectors: torch.Tensor  # [N, K] 特征向量
    
    # 物理量
    velocity: torch.Tensor  # [N, 3] 速度场
    pressure: torch.Tensor  # [N, 1] 压力场
    temperature: torch.Tensor  # [N, 1] 温度场
    
    # 元数据
    resolution_level: int  # 分辨率级别
    original_size: int  # 原始图大小
    downsample_ratio: float  # 下采样比例
```

### 训练数据格式

```python
@dataclass
class TrainingBatch:
    lr_graphs: List[FluidGraphData]  # 低分辨率图列表
    hr_graphs: List[FluidGraphData]  # 对应的高分辨率图
    mapping_matrices: List[torch.Tensor]  # LR到HR的映射矩阵
    batch_size: int
    device: torch.device
```

## 错误处理

### 数据解析错误处理

```python
class DataParsingError(Exception):
    """数据解析异常"""
    pass

class GraphConstructionError(Exception):
    """图构建异常"""
    pass

def safe_parse_plt(file_path: str) -> Optional[FluidGraphData]:
    try:
        # 解析逻辑
        return parsed_data
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"PLT文件解析失败: {e}")
        return None
```

### 训练稳定性处理

```python
class TrainingStabilizer:
    def __init__(self):
        self.gradient_clip_value = 1.0
        self.loss_scale_factor = 1.0
        
    def stabilize_training(self, loss_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # 梯度裁剪
        # 损失缩放
        # 异常检测
        return stabilized_losses
```

## 测试策略

### 单元测试

1. **数据解析测试**:
   - PLT文件格式验证
   - 节点和边提取正确性
   - 异常文件处理

2. **图构建测试**:
   - 图结构完整性
   - 拉普拉斯矩阵计算
   - 谱分解正确性

3. **网络组件测试**:
   - 生成器输出维度
   - 判别器收敛性
   - 损失函数计算

### 集成测试

1. **端到端流程测试**:
   - 完整训练流程
   - 推理性能验证
   - 内存使用监控

2. **物理一致性测试**:
   - 守恒定律验证
   - 边界条件检查
   - 数值稳定性

### 性能测试

```python
class PerformanceBenchmark:
    def benchmark_data_loading(self, dataset_size: int) -> float
    def benchmark_training_speed(self, batch_size: int) -> float  
    def benchmark_inference_time(self, graph_size: int) -> float
    def benchmark_memory_usage(self) -> Dict[str, float]
```

## 训练配置

### 超参数设置

```python
@dataclass
class TrainingConfig:
    # 网络参数
    generator_lr: float = 1e-4
    discriminator_lr: float = 1e-4
    hidden_dim: int = 256
    num_layers: int = 6
    
    # 训练参数  
    batch_size: int = 8
    num_epochs: int = 1000
    n_critic: int = 5  # 判别器更新次数
    
    # 损失权重
    lambda_gan: float = 0.01
    lambda_physics: float = 1.0
    lambda_spectral: float = 0.1
    lambda_feature_matching: float = 10.0
    lambda_gradient_penalty: float = 10.0
    
    # 其他
    save_interval: int = 100
    eval_interval: int = 50
    device: str = "cuda"
```

### 损失函数设计

```python
class CompositeLoss(nn.Module):
    def __init__(self, config: TrainingConfig):
        self.config = config
        
    def generator_loss(self, fake_output: Dict, real_graph: Data, 
                      fake_graph: Data) -> torch.Tensor:
        # GAN损失
        gan_loss = -torch.mean(fake_output['patch_score'])
        
        # 物理损失
        physics_loss = self.compute_physics_loss(fake_graph)
        
        # 谱损失  
        spectral_loss = self.compute_spectral_loss(real_graph, fake_graph)
        
        # 特征匹配损失
        fm_loss = self.compute_feature_matching_loss(fake_output)
        
        total_loss = (self.config.lambda_gan * gan_loss + 
                     self.config.lambda_physics * physics_loss +
                     self.config.lambda_spectral * spectral_loss +
                     self.config.lambda_feature_matching * fm_loss)
        
        return total_loss, {
            'gan': gan_loss, 'physics': physics_loss,
            'spectral': spectral_loss, 'fm': fm_loss
        }
```

## 评估指标

### 定量指标

1. **重构精度**:
   - RMSE (速度、压力、温度)
   - MAE (平均绝对误差)
   - PSNR (峰值信噪比)

2. **物理一致性**:
   - 散度L2范数: $\|\nabla \cdot \mathbf{u}\|_2$
   - 涡量误差: $\|\omega_{pred} - \omega_{true}\|_2$
   - NSE残差: $\|R_{NSE}\|_2$

3. **频谱保真度**:
   - 谱能量误差
   - 频率响应相似度
   - 高频成分恢复率

### 定性评估

1. **可视化对比**:
   - 流线图对比
   - 压力等值面
   - 速度矢量场

2. **工程指标**:
   - 升阻力系数误差
   - 表面压力分布
   - 分离点位置

## 部署考虑

### 模型优化

```python
class ModelOptimizer:
    def quantize_model(self, model: nn.Module) -> nn.Module
    def prune_model(self, model: nn.Module, sparsity: float) -> nn.Module
    def export_onnx(self, model: nn.Module, save_path: str) -> None
```

### 推理服务

```python
class InferenceService:
    def __init__(self, model_path: str):
        self.generator = self.load_model(model_path)
        
    def predict(self, lr_graph: FluidGraphData) -> FluidGraphData:
        with torch.no_grad():
            hr_graph = self.generator(lr_graph)
        return hr_graph
    
    def batch_predict(self, lr_graphs: List[FluidGraphData]) -> List[FluidGraphData]:
        # 批量推理实现
        pass
```

这个设计文档提供了完整的系统架构，涵盖了从数据处理到模型部署的所有关键组件，为后续的实现提供了清晰的技术路线图。