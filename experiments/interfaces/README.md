# 分界证据与方向自适应二分

两个模块位于 [heads.py](heads.py)，通过已有模型工厂分别注册为 `interface_evidence` 和 `direction_partition`。不影响生产版 NestPose。建议将结果作为人工核查提议，保留原图和原掩膜。

## 模块和开关

| 模式 | 参数 | 用途 |
|---|---|---|
| 上轮基线 | `--gate prior --head old` | 沿用上一轮 adaptive，只拆不合 |
| 只开 A | `--gate fused --head old` | 只换候选打分 |
| 只开 B | `--gate prior --head routed` | 只换方向与分界 |
| A 和 B | `--gate fused --head routed` | 本轮预设主方案 |
| 辅助比较 | `--gate evidence` 或 `--head coupled` | 单用证据分数，或让热图也参与方向选择 |

这些开关控制最终决策。独立脚本总是计算原模型及 A、B 的分数与候选，方便在相同输入下复核。禁用某个决策分支不会减少加载的权重数。单图分数与路由权重没有做生物概率校准。

- A 利用预测子体内部的亮度梯度、局部收窄、母体坐标和图像特征输出软界面图。最高 24 个支持位置的 logit 均值经 sigmoid 变为分数。训练含像素损失和全局监督。主方案与上一轮分类分数等权平均。
- B 在预测叶绿体支持内按两个坐标轴的标准差归一坐标，产生法线 0°、45°、90°、135° 的原型。每个方向都学习局部修正和路由分数。方向代表标准化坐标中的法线，不能直接解读为原生物理角度。训练可以任意交换两个子体的编号。
- 两个模块都只处理同一细胞中一个合格的预测叶绿体。保持细胞标签与叶绿体前景，最多增加一个子体 ID。原来漏掉的前景和错误母体不在此脚本的修复范围。

## 运行

从仓库根目录启动，使用已有依赖和单张可用的 BF16 CUDA 卡。脚本需要上轮 `outputs/archive/shape_priors/fit` 中的三个最终 adaptive 模型、本轮 `outputs/archive/interface_routing/fit` 的最终模型和收据，以及同一网格的 RGB、细胞和叶绿体实例图。指定细胞时提供预测细胞 ID。不要把子体 ID 或人工真值 ID 传给 `--parents`。

先确认物理卡空闲，再设置单卡环境。归档的运行脚本保留了实验当时的目录结构。当前代码从下列路径加载模块，省略 `--parents` 时使用自动门槛。

```bash
export PYTHONPATH="$PWD/src:$PWD/experiments/nested:$PWD/experiments/priors:$PWD/experiments/interfaces"
export CUDA_VISIBLE_DEVICES="${GPU:?choose an idle GPU}"
python experiments/interfaces/apply_modules.py \
  --image "$IMAGE" --cell "$CELL_MASK" --child "$CHILD_MASK" \
  --gate fused --head routed --output "$NEW_DIRECTORY"
```

输出为原网格的 `proposed.tif`、按预测母体 ID 排列的 `evidence.npz` 和逐例 `receipt.json`。后者包含实际新 ID、原 ID、候选分数及选择方向。未通过门槛或形态限制的实例保持原样，已有输出目录会被拒绝。

## 多视野复核顺序

[review_queue.py](review_queue.py) 读取包含 `field,image,cell,child` 四列的 CSV。字段是互不重复的视野名，路径相对 CSV 目录或使用绝对路径。无需标注。按分界证据跨视野排序后，调用 B 生成指定名额的提议。

```bash
python experiments/interfaces/review_queue.py \
  --manifest "$INPUT_CSV" --priority evidence --budget 10 --output "$NEW_DIRECTORY"
```

只为入选的视野写入 TIFF。每幅图保留原来没有入选的实例。若入选但面积或归属检查拒绝切分，CSV 的新增 ID 为空。复核名额表示展示候选的数量，不能当作自动接受的数量。排序受这批图的组成影响。

## 再训练

[labels.py](labels.py) 从上轮 29 个训练视野的缓存与人工掩膜构造界面监督。[fit_modules.py](fit_modules.py) 在 GPU 上拟合、交叉预测和校准。[score_modules.py](score_modules.py) 先固定无标签决策，之后使用标注评价，并另算给定位置的条件结果。[aggregate.py](aggregate.py) 生成汇总和配对统计。[feedback.py](feedback.py) 与 [feedback_score.py](feedback_score.py) 对照空间耦合和固定复核名额。[verify_modules.py](verify_modules.py) 校验检查点、实际掩膜和原生网格结果。具体数据依赖和命令见工作区 `outputs/archive/interface_routing/reproduction.md`。重训应使用全新实验目录，保留原运行。
