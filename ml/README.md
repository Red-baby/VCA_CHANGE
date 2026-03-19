# ML 训练与测试代码

这个目录提供一套最小可落地的随机森林训练方案，用于在已经生成好的帧级数据集上训练 6 个独立模型：

- `I`
- `P`
- `B_TL1`
- `B_TL2`
- `B_TL3`
- `B_TL4`

其中 `B_TL1 ~ B_TL4` 分别对应层级 B 结构中的 4 个时域等级。

## 1. 数据前提

先用仓库里的两个步骤生成训练数据：

1. 用 `vca` 导出 GOP16 固定参考特征日志。
2. 用 [build_rc_dataset.py](/E:/Git/VCA/scripts/build_rc_dataset.py#L1) 把 VCA 特征和编码日志合并成一个 CSV。

默认使用的数据集关键列如下：

- 输入特征：`enc_qp` 和 VCA 导出的内容/参考/时序特征
- 目标列：`enc_psnr`
- 分组列：`sequence`
- 帧类型列：`frame_type`
- B 帧层级列：`temporal_layer`

这里默认不使用 `enc_qpa` 做输入。原因是 `enc_qpa` 属于编码后统计量，把它当输入会引入目标泄漏。

## 2. 特征划分

### I 模型

使用当前帧内容特征：

- `enc_qp`
- `L`
- `E`
- `avgU`
- `energyU`
- `avgV`
- `energyV`
- `entropy`
- `entropyU`
- `entropyV`
- `edgeDensity`

### P 模型

在 I 模型基础上，增加 `ref0` 参考特征和与 `ref0` 的差分及时序特征：

- `ref0_*`
- `delta_*_ref0`
- `h_ref0`

### B 模型

在当前帧特征基础上，使用双参考特征：

- `ref0_*`
- `ref1_*`
- `delta_*_ref0`
- `delta_*_ref1`
- `h_ref0`
- `h_ref1`
- `h_ref01`
- `dist_ref0`
- `dist_ref1`
- `mini_gop_offset`

## 3. 训练

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run01
```

默认行为：

- 回归目标：`enc_psnr`
- 模型：`RandomForestRegressor`
- 树数：`400`
- 测试集占比：`0.2`
- 优先按 `sequence` 分组切分训练/测试
- 当 `sequence` 数不足 2 时，自动退化为行级随机切分

训练完成后会在输出目录生成：

- `manifest.json`
- `metrics.csv`
- `feature_importance.csv`
- `predictions.csv`
- `models\*.joblib`

如果你只想训练部分模型，例如只训练 `P`、`B_TL2`、`B_TL3`：

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run02 ^
  --models P,B_TL2,B_TL3
```

如果你想改成预测 `enc_mse`：

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run_mse ^
  --target enc_mse
```

## 4. 整集评估

训练完成后，可以对一个数据集做整集评估：

```bash
python E:\Git\VCA\ml\evaluate_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --model-dir E:\data\ml_runs\run01\models ^
  --output-dir E:\data\ml_runs\run01\eval
```

输出内容：

- `metrics.csv`
- `predictions.csv`
- `summary.json`

## 5. 推理预测

如果你只想对数据集打分，不做误差评估：

```bash
python E:\Git\VCA\ml\predict_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --model-dir E:\data\ml_runs\run01\models ^
  --output-csv E:\data\ml_runs\run01\pred_only.csv
```

输出会保留原始列，并新增：

- `model_name`
- `pred_enc_psnr` 或 `pred_<target>`

## 6. 说明

这套代码遵循当前仓库已经生成的数据语义：

- 使用固定 GOP16 参考关系
- 不满 16 的尾部 mini-GOP 在特征阶段已经被忽略
- 训练阶段按 `frame_type` 和 `temporal_layer` 拆模型

如果你下一步要做的是“给定 QP 预测 PSNR”，这套代码已经可以直接训练。如果你后面想把目标切换成 `enc_mse` 或 `log(enc_mse)`，建议直接复用这套框架，只替换 `--target` 或在训练脚本里再加一层目标变换。
