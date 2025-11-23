# 下采样算法说明文档

## 📁 最终保留的算法文件

本项目经过多次探索和优化，最终保留了以下两个核心算法文件：

### 1. **feature_smoothing_downsampler.py** ⭐ 推荐使用
**特征平滑下采样算法**

#### 核心思想：
- **不删除节点**：保持所有节点和连接关系完全不变
- **只修改特征值**：对部分节点的物理量进行距离加权平滑
- **完美避免网格问题**：无几何形状、封闭性、光滑性问题

#### 算法原理：
```
下采样比例 ratio = 0.6 (可调整)
- 保留原始值：60% 的节点保持原始物理量（优先保留关键区域）
- 特征平滑：40% 的节点使用邻居节点的距离加权平均

平滑公式：
  对于节点 i 的邻居 {j1, j2, ..., jn}
  距离 {d1, d2, ..., dn}
  权重 wi = 1 / (di + ε)
  平滑后特征值 = Σ(wi × feature_ji) / Σ(wi)
```

#### 优势：
✅ 网格结构完全不变（30,448个节点，60,892个三角形）  
✅ 飞行器几何形状完美保持  
✅ 表面封闭性无问题  
✅ 网格光滑性无问题  
✅ 无连接关系空洞  
✅ 可视化完美显示  

#### 使用方法：
```bash
python feature_smoothing_downsampler.py
```

#### 输出文件：
```
outputs/feature_smoothing_test/feature_smoothed_surface.plt
```

#### 参数调整：
在代码中修改 `ratio` 参数：
```python
result = downsampler.feature_smoothing_downsample(plt_data, 0.6)  # 60% 保留，40% 平滑
```

---

### 2. **generate_difference_plt.py**
**差值可视化工具**

#### 功能：
生成原始数据与下采样数据的差值PLT文件，用于可视化对比分析。

#### 生成的文件：
1. **absolute_difference.plt**：绝对差值
   - 变量：DIFF_Density, DIFF_Pressure, DIFF_Temperature 等
   
2. **relative_difference.plt**：相对差值（百分比）
   - 变量：REL_DIFF_Density_PCT, REL_DIFF_Pressure_PCT 等

#### 使用方法：
```bash
python generate_difference_plt.py
```

#### 输出目录：
```
outputs/comparison_analysis/
├── absolute_difference.plt
├── relative_difference.plt
└── README.md
```

#### 在Tecplot中可视化：
1. 加载原始数据：`data1/HTFJ-01_001_H10M005_A00000B00000.dat`
2. 加载下采样数据：`outputs/feature_smoothing_test/feature_smoothed_surface.plt`
3. 加载差值数据：`outputs/comparison_analysis/*.plt`
4. 创建对比视图，观察差异分布

---

## 🎯 推荐工作流程

### Step 1: 生成下采样数据
```bash
python feature_smoothing_downsampler.py
```

### Step 2: 生成差值对比文件
```bash
python generate_difference_plt.py
```

### Step 3: 在Tecplot中可视化
- 加载所有生成的PLT文件
- 创建对比视图
- 分析下采样质量

---

## 📊 下采样质量评估

### 关键指标：
1. **保留区域（60%）**：
   - 前缘、后缘、翼尖等关键区域
   - 差值应该 ≈ 0

2. **平滑区域（40%）**：
   - 机翼中部、机身平滑面
   - 差值取决于邻居节点的物理量差异

3. **相对差值评估**：
   - < 5%：质量优秀
   - 5-10%：可接受
   - > 10%：需要关注

---

## 🔧 参数调整建议

### 调整保留比例：
```python
# 更保守（保留更多原始值）
result = downsampler.feature_smoothing_downsample(plt_data, 0.7)  # 70% 保留

# 更激进（更多平滑）
result = downsampler.feature_smoothing_downsample(plt_data, 0.5)  # 50% 保留
```

### 调整优先保留区域：
在 `_aircraft_aware_selection` 方法中修改：
```python
priorities = [
    (x_coords < (x_min + 0.05 * x_range), 0.95, "Leading edge"),  # 前缘保留95%
    (x_coords > (x_max - 0.08 * x_range), 0.85, "Trailing edge"), # 后缘保留85%
    (np.abs(y_coords) > (y_max - 0.12 * y_range), 0.90, "Wing tips"), # 翼尖保留90%
    (np.abs(y_coords) < (0.15 * y_range), 0.70, "Wing root"),     # 翼根保留70%
]
```

---

## 📝 算法演进历史

本项目经历了多个算法版本的探索：

1. ❌ **节点删除法**：删除节点导致网格拓扑问题
2. ❌ **连接关系重建法**：难以保证表面封闭性
3. ❌ **洞洞填充法**：计算复杂，效果不理想
4. ✅ **特征平滑法**：完美解决所有问题（最终方案）

---

## 🎓 适用场景

### 适合使用特征平滑下采样的场景：
✅ GNN-GAN超分辨率训练的低分辨率输入  
✅ 需要保持网格结构的流场数据降维  
✅ 可视化对比分析  
✅ 快速原型验证  

### 不适合的场景：
❌ 需要真正减少节点数量的场景  
❌ 内存受限的极端情况  

---

## 📞 技术支持

如有问题或建议，请参考：
- 代码注释
- `outputs/comparison_analysis/README.md`
- 本文档

---

## 🎉 总结

**特征平滑下采样算法**是经过多次探索后的最优解决方案，它通过保持网格结构不变、只修改特征值的方式，完美避免了传统下采样方法的所有网格拓扑问题，是GNN-GAN超分辨率项目的理想选择。
