# VCA 项目协作指令书

本文件面向后续接手本仓库的大模型或自动化代理，不是面向普通最终用户的营销式 README。
目标是让后续模型在最短时间内理解本项目当前改动的背景、数据语义、执行入口、训练流程和关键约束，避免重复试错。

---

## 1. 项目目标

当前这套改动的目标不是泛化地扩展 VCA，而是围绕一个**固定编码配置**构建一条完整数据链路：

- 编码结构：`GOP16 = bbbbbbbbbbbbbbbp`
- mini-GOP 长度：16
- 大 GOP / intra period：默认 125
- 第 0 帧为 I 帧，第 125 帧为 I 帧
- `P` 帧参考前一个 mini-GOP 的 `P` 帧；第一个 mini-GOP 的 `P` 帧参考 `I`
- `B` 帧参考关系固定，按层级 B 结构写死
- 尾部不满 16 的 mini-GOP 直接忽略

最终目的：

1. 从原始序列中提取适合 `I / P / B(按时域层)` 的 VCA 特征
2. 将这些特征与编码日志中的 `QP / PSNR / bits / mse / vmaf` 对齐
3. 形成一个统一训练数据集
4. 基于该数据集训练 6 个随机森林模型：
   - `I`
   - `P`
   - `B_TL1`
   - `B_TL2`
   - `B_TL3`
   - `B_TL4`

这里的建模目标默认是：

- 输入：`enc_qp + VCA 特征`
- 输出：`enc_psnr`

注意：

- 这里用的是**编码日志中的实际 QP**，不是 VCA 本身生成的量
- `enc_qpa` 默认**不作为输入特征**，因为它属于编码后统计量，容易引入目标泄漏

---

## 2. 当前改动概览

本仓库已经完成以下 4 组改动。

### 2.1 VCA 内部新增 GOP16 固定参考特征导出

新增文件：

- `source/apps/common/stats/Gop16FeatureFile.h`
- `source/apps/common/stats/Gop16FeatureFile.cpp`

功能：

- 基于固定 GOP16 参考关系导出帧级训练特征
- 输出 `I/P/B` 的固定参考信息、参考帧特征、差分特征、时序特征
- 直接计算：
  - `h_ref0`
  - `h_ref1`
  - `h_ref01`

这里的 `h_*` 不是编码器残差，也不是帧均值差，而是按 VCA 块级能量做：

```text
mean(abs(Eblk_cur - Eblk_ref)) / 18
```

尾部 mini-GOP 少于 16 帧时不输出该段样本。

### 2.2 VCA CLI 扩展

已扩展 `vca` 的命令行参数：

- `--gop16-feature-csv`
- `--intra-period`

并额外支持一种方便批处理的行为：

- 如果 `--gop16-feature-csv` 传入的是**一个已存在目录**
- 则输出文件自动命名为 `<input_stem>.log`

例如：

```bash
vca.exe --input E:\data\abc.y4m --gop16-feature-csv E:\data\vca_features
```

会生成：

```text
E:\data\vca_features\abc.log
```

注意：

- 文件扩展名虽然是 `.log`
- 但文件内容仍然是 **CSV 表**

### 2.3 编码日志解析与数据集合并

新增/扩展脚本：

- `scripts/build_rc_dataset.py`
- `scripts/run_vca_rc_dataset_pipeline.py`

职责分工：

- `build_rc_dataset.py`
  - 负责读取 VCA 特征日志和编码日志
  - 按 `序列名(stem) + poc` 对齐
  - 合并成最终训练数据集

- `run_vca_rc_dataset_pipeline.py`
  - 一键批量执行两步：
    1. 跑 VCA，生成每条序列的特征日志
    2. 合并日志，输出最终数据集

日志解析规则来自历史经验规则，核心策略如下：

- 只取**最后一个** `Encoding at pass 2` 之后的内容
- `RC` 记录允许不是行首
- 允许中间带 `(static scene)` 一类标签
- 默认排除 `O` overlay 帧
- 提取字段：
  - `timestamp`
  - `type`
  - `qp`
  - `qpa`
  - `bits`
  - `psnr`
  - `mse`
  - `vmaf`（若存在）

### 2.4 机器学习训练与测试代码

新增目录：

- `ml`

包含：

- `ml/model_config.py`
- `ml/utils.py`
- `ml/train_models.py`
- `ml/evaluate_models.py`
- `ml/predict_models.py`
- `ml/README.md`
- `ml/requirements.txt`

用途：

- 自动按 `I / P / B_TL1 / B_TL2 / B_TL3 / B_TL4` 拆模型
- 使用 `RandomForestRegressor`
- 支持训练、整集评估和纯预测

---

## 3. GOP16 固定参考语义

这一部分非常关键。后续所有特征、训练和推理都依赖这一前提。

对于一个 mini-GOP 左锚点 `s` 和右锚点 `s+16`，固定关系是：

```text
offset  type   ref0   ref1   temporal_layer
1       B      0      2      4
2       B      0      4      3
3       B      2      4      4
4       B      0      8      2
5       B      4      6      4
6       B      4      8      3
7       B      6      8      4
8       B      0      16     1
9       B      8      10     4
10      B      8      12     3
11      B      10     12     4
12      B      8      16     2
13      B      12     14     4
14      B      12     16     3
15      B      14     16     4
16      P      0      -      0
```

含义：

- `ref0/ref1` 是相对于左锚点 `s` 的 offset
- `P` 帧只有一个参考
- 第一个 mini-GOP 中 `P` 的左参考是 `I`
- 之后的 mini-GOP 中 `P` 的左参考是前一个 `P`

注意：

- 该关系已在代码中硬编码
- 后续模型不要再尝试从码流侧“重新推理参考关系”
- 如果编码器参考图变了，必须同步改 `Gop16FeatureFile.cpp`

---

## 4. VCA 特征文件内容

VCA 输出的 GOP16 特征日志会包含以下几类列。

### 4.1 基础标识列

- `poc`
- `gop_start_poc`
- `mini_gop_anchor_poc`
- `frame_type`
- `temporal_layer`
- `mini_gop_offset`
- `ref0_poc`
- `ref1_poc`
- `dist_ref0`
- `dist_ref1`

### 4.2 当前帧内容特征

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

### 4.3 参考帧特征

- `ref0_*`
- `ref1_*`

### 4.4 当前帧与参考帧差分

- `delta_L_ref0`
- `delta_E_ref0`
- `delta_entropy_ref0`
- `delta_edgeDensity_ref0`
- `delta_L_ref1`
- `delta_E_ref1`
- `delta_entropy_ref1`
- `delta_edgeDensity_ref1`

### 4.5 时序特征

- `h_ref0`
- `h_ref1`
- `h_ref01`

---

## 5. 最终训练数据集语义

最终训练 CSV 不是“每个序列一个文件”，而是：

- `feature-dir` 中每个序列一个 `.log`
- 然后将所有能匹配上的序列合并成**一个总 CSV**

总 CSV 中每一行是一个样本帧，并保留：

- `sequence`
- `feature_file`
- `encoder_log`
- 全部 VCA 特征列
- 编码日志列：
  - `enc_frame_type_raw`
  - `enc_frame_type`
  - `enc_qp`
  - `enc_qpa`
  - `enc_bits`
  - `enc_psnr`
  - `enc_mse`
  - `enc_vmaf`

因此：

- 训练脚本不需要你先手工拆 I/P/B
- 训练脚本会自动基于：
  - `frame_type`
  - `temporal_layer`
  做模型拆分

---

## 6. 数据流水线使用方法

### 6.1 分步执行

先跑 VCA：

```bash
E:\Git\VCA\build\source\apps\vca\Debug\vca.exe ^
  --input E:\data\seq1.y4m ^
  --gop16-feature-csv E:\data\vca_features ^
  --intra-period 125
```

如果输入是 raw yuv，再补：

```bash
--input-res 1920x1080 --input-depth 8 --input-csp 420
```

然后做数据集合并：

```bash
python E:\Git\VCA\scripts\build_rc_dataset.py ^
  --feature-dir E:\data\vca_features ^
  --log-dir D:\new_1080p_high\logs ^
  --output E:\data\rf_dataset.csv
```

### 6.2 一键流水线执行

推荐直接使用一键脚本：

```bash
python E:\Git\VCA\scripts\run_vca_rc_dataset_pipeline.py ^
  --input-dir E:\data\sequences ^
  --feature-dir E:\data\vca_features ^
  --log-dir D:\new_1080p_high\logs ^
  --output E:\data\rf_dataset.csv ^
  --vca-bin E:\Git\VCA\build\source\apps\vca\Debug\vca.exe ^
  --threads 8
```

raw yuv 时：

```bash
python E:\Git\VCA\scripts\run_vca_rc_dataset_pipeline.py ^
  --input-dir E:\data\sequences ^
  --feature-dir E:\data\vca_features ^
  --log-dir D:\new_1080p_high\logs ^
  --output E:\data\rf_dataset.csv ^
  --vca-bin E:\Git\VCA\build\source\apps\vca\Debug\vca.exe ^
  --input-res 1920x1080 ^
  --input-depth 8 ^
  --input-csp 420
```

常用可选参数：

- `--intra-period 125`
- `--frames N`
- `--skip N`
- `--pass pass2`
- `--skip-existing-features`

---

## 7. 机器学习训练与测试

### 7.1 训练

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run01
```

默认行为：

- 目标列：`enc_psnr`
- 模型：随机森林回归
- 树数：400
- 测试集比例：0.2
- 优先按 `sequence` 做分组切分

注意：

- 如果数据里只有 1 条序列，无法做真正的按序列切分
- 此时训练脚本会退化成行级随机切分
- 这只适合 smoke test，不适合正式评估

### 7.2 只训练部分模型

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run02 ^
  --models P,B_TL2,B_TL3
```

### 7.3 切换目标列

预测 `enc_mse`：

```bash
python E:\Git\VCA\ml\train_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --output-dir E:\data\ml_runs\run_mse ^
  --target enc_mse
```

### 7.4 评估

```bash
python E:\Git\VCA\ml\evaluate_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --model-dir E:\data\ml_runs\run01\models ^
  --output-dir E:\data\ml_runs\run01\eval
```

### 7.5 纯预测

```bash
python E:\Git\VCA\ml\predict_models.py ^
  --dataset-csv E:\data\rf_dataset.csv ^
  --model-dir E:\data\ml_runs\run01\models ^
  --output-csv E:\data\ml_runs\run01\pred_only.csv
```

---

## 8. 模型拆分规则

训练代码已经内置以下模型规范：

- `I`
- `P`
- `B_TL1`
- `B_TL2`
- `B_TL3`
- `B_TL4`

规则：

- `I`：只用当前帧内容特征
- `P`：当前帧 + `ref0` 特征 + 与 `ref0` 的差分 + `h_ref0`
- `B_TL1~4`：当前帧 + `ref0/ref1` 特征 + 双向差分 + `h_ref0/h_ref1/h_ref01` + 参考距离

这意味着：

- 最终训练 CSV 可以混合所有帧类型
- 训练脚本会自己筛选不同模型的数据子集

---

## 9. 后续模型接手时的首选工作流

如果后续大模型需要继续这个项目，建议按照下面顺序理解和执行。

### 9.1 先看这些文件

优先级从高到低：

1. `AGENTS.md`
2. `source/apps/common/stats/Gop16FeatureFile.cpp`
3. `scripts/run_vca_rc_dataset_pipeline.py`
4. `scripts/build_rc_dataset.py`
5. `ml/model_config.py`
6. `ml/train_models.py`

### 9.2 先确认这几个事实

后续模型不要靠猜：

- 当前项目的参考图是**固定 GOP16**
- 训练目标默认是 `enc_psnr`
- 特征日志按序列拆分，最终数据集按多序列合并
- 尾部不满 16 的 mini-GOP 已被忽略
- `enc_qpa` 默认不应作为训练输入

### 9.3 如果要改编码结构

必须同步检查：

- `Gop16FeatureFile.cpp` 中的固定参考表
- `frame_type / temporal_layer` 的语义
- `ml/model_config.py` 中的模型划分

不能只改其中一处。

### 9.4 如果要改目标列

例如改成：

- `enc_mse`
- `log(enc_mse)`
- `bits`

则要同步检查：

- 训练脚本目标列
- 预测输出列命名
- 评估指标是否还合理

---

## 10. 常见误区

### 10.1 不要把 VCA 自带的 `h` 当成编码参考时序特征

VCA 原始 `complexity-csv` 里的 `h` 是“当前帧与上一输出帧”的时序量，不是按你这里固定 `ref0/ref1` 算的编码参考特征。

当前项目已经绕过这个问题，改成显式计算：

- `h_ref0`
- `h_ref1`
- `h_ref01`

### 10.2 不要把所有 B 帧混成一个模型

这个项目已经明确采用分时域层建模：

- `B_TL1`
- `B_TL2`
- `B_TL3`
- `B_TL4`

如果后续把所有 B 帧重新混成一个模型，需要有明确证据说明这样更优。

### 10.3 不要把单序列测试结果当正式结论

单序列时：

- 无法按 `sequence` 做训练/测试隔离
- 只能退化为行级随机切分

这会高估泛化能力。

### 10.4 不要忽略文件名匹配规则

特征日志和编码日志的关联是按：

- `stem(feature_log) == stem(encoder_log)`

所以：

- VCA 特征目录输出时必须保留和序列同名
- 编码日志文件名必须和序列名可对齐

---

## 11. 最低验证要求

只要改了以下任一类逻辑，就至少做一次真实运行验证：

- VCA 特征导出
- 日志解析
- 数据集合并
- 模型训练/评估/预测

最低验证标准：

1. 进程退出码正常
2. 目标输出文件存在且非空
3. 至少覆盖：
   - 一条 I 样本
   - 一条 P 样本
   - 一条 B 样本
4. 若是数据集合并脚本，还要确认：
   - `missing_log_pocs` 合理
   - `type_mismatches` 为空或可解释
5. 若是模型脚本，还要确认：
   - `models/*.joblib` 已生成
   - `metrics.csv` 已生成

---

## 12. 推荐后续改进方向

后续如果继续扩展，优先考虑这些方向：

1. 在训练脚本中显式支持 `log(enc_mse)` 目标
2. 支持模型参数搜索：
   - `n_estimators`
   - `max_depth`
   - `min_samples_leaf`
3. 增加按序列留一验证或 K-fold 分组验证
4. 输出更完整的误差报告：
   - 每模型误差分布
   - 每序列误差分布
   - 不同 QP 段误差
5. 如果未来编码结构不再固定 GOP16，再把参考图从硬编码升级为外部配置

---

## 13. 最后结论

对于后续大模型，最重要的事实只有四条：

1. 这是一个围绕**固定 GOP16 参考图**构建的数据与建模工程，不是泛化 VCA 改造工程。
2. 当前已经打通了：
   - VCA 特征提取
   - 编码日志对齐
   - 多序列数据集合并
   - `I/P/B_TL1~4` 六模型训练评估预测
3. 最终数据集是**多序列合并成一个 CSV**，不是每序列一个训练文件。
4. 后续任何改动都必须先确认：编码结构、参考关系、目标列、数据语义是否仍然一致。
