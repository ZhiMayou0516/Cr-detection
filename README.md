# 基于碳点荧光显影的 Cr(VI) 智能可视化检测

本项目面向六价铬 Cr(VI) 的荧光显色检测场景，结合碳点荧光传感、图像特征提取和机器学习回归模型，实现从试纸/样品图像到 Cr(VI) 浓度预测的基础分析流程。项目当前包含图像预处理、特征构建、模型训练、结果评估和 PyQt5 可视化界面，可用于饮用水、地下水等样品中 Cr(VI) 浓度的定量分析探索。

> 说明：本仓库主要用于科研实验、算法验证和演示展示，不应直接作为临床诊断或环境执法检测结果使用。实际应用仍需结合标准检测方法、样品前处理流程和更大规模实验验证。

## 项目功能

- 荧光图像读取与预处理：支持读取不同浓度文件夹下的 JPG 图像，并进行 RGB 通道转换、图像平滑等基础处理。
- 图像特征提取：提取 RGB 均值、标准差、中位数分位特征，以及 KMeans 聚类中心等颜色分布特征。
- Cr(VI) 浓度回归建模：支持 Ridge、SVR、Linear Regression 和 XGBoost 等回归模型。
- 模型保存与加载：训练完成后保存模型和标准化器，用于后续单张图像浓度预测。
- PyQt5 图形界面：提供数据预处理、模型训练和浓度预测三个页面，便于演示和交互操作。
- 实验结果记录：仓库中保留了饮用水、地下水、有/无碳点条件下的部分数据表和模型评估日志。

## 项目结构

```text
Cr-detection-main/
├── README.md
└── cr/
    ├── a_pyqt_test/
    │   └── main.py                         # PyQt5 可视化界面：预处理、训练、预测
    ├── data_and_results/
    │   ├── 4groundwater_withCDs_8.csv       # 地下水 + 碳点条件下的特征数据
    │   ├── redrinkingwater_withCDs_8.csv    # 饮用水 + 碳点条件下的特征数据
    │   ├── noCDs_1_8_sort.csv              # 饮用水无碳点条件下的特征数据
    │   ├── noCDs_2_8_sort.csv              # 地下水无碳点条件下的特征数据
    │   ├── result.TXT                      # 已有实验结果记录
    │   └── Linear.TXT                      # 线性模型相关结果记录
    ├── dataset/
    │   ├── new_create_dataset_Cr_CDS.py
    │   ├── new_create_dataset_drinkingwater_withCDs.py
    │   ├── new_create_dataset_drinkingwater_withoutCDs.py
    │   ├── new_create_dataset_groundwater_withCDs.py
    │   └── new_create_dataset_groundwater_withoutCDs .py
    └── test/
        ├── test_Cr_CDS.py
        ├── test_Cr_CDS_2.py
        ├── test_Cr_CDS_3.py
        ├── test_Cr_CDS_4.py
        ├── test_Cr_CDS_6.py
        ├── test_Cr_CDS_pca.py
        ├── test_drinkingwater_withCDs_8.py
        ├── test_drinkingwater_withoutCDs_8.py
        ├── test_groundwater_withCDs_8.py
        └── test_groundwater_withoutCDs_8.py
```

## 环境依赖

建议使用 Python 3.8–3.10。可以通过 conda 创建独立环境：

```bash
conda create -n cr_detection python=3.9 -y
conda activate cr_detection
```

安装主要依赖：

```bash
pip install numpy pandas scipy scikit-learn xgboost opencv-python PyQt5 matplotlib scikit-image tqdm joblib
```

如果只运行 PyQt5 界面，核心依赖主要包括：

```bash
pip install numpy pandas scipy scikit-learn xgboost opencv-python PyQt5 matplotlib joblib
```

## 快速开始

进入项目根目录：

```bash
cd Cr-detection-main
```

启动可视化界面：

```bash
python cr/a_pyqt_test/main.py
```

界面包含三个主要模块：

### 1. 数据预处理

在“数据预处理”页面中选择图像数据集文件夹，输入类别名称、聚类数量和浓度列表后，点击“开始预处理”。程序会自动读取各浓度子文件夹中的图像，提取颜色特征并保存为 CSV 数据表。

推荐的数据组织方式如下：

```text
datasets/
└── drinkingwater_withCDs/
    ├── 5/
    │   ├── sample_001.jpg
    │   └── sample_002.jpg
    ├── 10/
    ├── 15/
    └── ...
```

需要注意，部分脚本默认检索 `.jpg`，PyQt 预处理模块中默认检索 `.JPG`。如果读不到图片，优先检查图片后缀大小写是否一致。

### 2. 模型训练

在“模型训练”页面中选择已经整理好的 CSV 文件，点击“开始训练”。程序会读取前 11 列作为图像特征，最后一列作为 Cr(VI) 浓度标签，完成数据清洗、标准化、训练/测试划分和模型训练。

当前界面支持的模型包括：

- Ridge Regression
- Support Vector Regression, SVR
- Linear Regression
- XGBoost Regressor

训练完成后，模型文件会保存到：

```text
saved_models/
├── Ridge.pkl
├── SVR.pkl
├── LinearRegression.pkl
├── XGBRegressor.pkl
└── scaler.pkl
```

### 3. 浓度预测

在“浓度预测”页面中选择已训练好的模型，再选择待检测图像。程序会自动提取图像特征，加载标准化器和回归模型，并输出预测浓度。

输出示例：

```text
预测浓度: 24.58 μg/L
```

## 特征设计

项目中主要使用颜色空间统计特征和聚类特征描述荧光图像：

| 特征类型 | 说明 |
| --- | --- |
| RGB 均值 | 反映图像整体颜色强度 |
| RGB 标准差 | 反映图像颜色分布波动 |
| RGB 中位数 | 反映颜色分布的稳健中心 |
| KMeans 聚类中心 | 描述图像像素强度的主要分布区间 |

在部分旧版脚本中，特征由 3 个 RGB 均值和 8 个 KMeans 聚类中心组成，共 11 个输入特征；在 PyQt 界面版本中，预处理和预测模块使用 RGB 均值、标准差、中位数以及 2 个 KMeans 聚类中心，共 11 个输入特征。

## 已有实验结果

仓库中 `cr/data_and_results/result.TXT` 记录了不同样本条件下的模型测试结果。部分结果如下：

| 样品条件 | 特征组合 | 表现较好的模型 | R² |
| --- | --- | --- | --- |
| 饮用水，无 N-BCDs | RGB | SVR | 0.6783 |
| 饮用水，有 N-BCDs | RGB | XGBoost | 0.8268 |
| 饮用水，有 N-BCDs | RGB + KMeans | Linear Regression | 0.9571 |
| 地下水，无 N-BCDs | RGB + KMeans | SVR | 0.9350 |
| 地下水，有 N-BCDs | RGB | Ridge | 0.9197 |
| 地下水，有 N-BCDs | RGB + KMeans | Linear Regression | 0.9681 |

这些结果说明，加入碳点荧光响应和 KMeans 颜色分布特征后，模型对 Cr(VI) 浓度的回归拟合能力明显提升。不过当前结果仍依赖已有实验数据规模、拍摄条件和样品体系，后续需要通过更多重复实验和外部样本验证模型泛化能力。

