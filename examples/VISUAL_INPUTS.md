# 对新决策模型运行三种视觉输入检查

本例比较同骨干的普通与决策checkpoint，并分别保留人类适配前后。三种输入始终预测原图的人类选择，四指标与原2000次配对抽样不变。所有训练epoch和温度在来源验证集固定，不能为每个输入视图或外部测试重新拟合。

## 复算已有完整对照

```sh
python -m hudec --bundle bundle visual-score \
  --protocol external/low-pass/source_nonoverlap \
  --config bundle/visual_inputs/configs/external/low-pass/source_nonoverlap/qwen_intern_s0.json \
  --output results/three-views.json
```

54份配置覆盖两组模型配对、三折、三种子和三个评测范围。每份有三种输入及适配前底座、适配前决策、人类适配底座、人类适配决策四个必要角色，另提供两份正确答案控制。报告包含每个输入的适配前差距、适配后差距、二者直接差值，以及输入干预对该差值的配对影响。NLL越低越好，另三项越高越好，不能用同一正负标签判断所有指标。

## 输出没有答案的请求

```json
{"model-vs-human":"/DATA/model-vs-human","imagenet16h":"/DATA/ImageNet16H"}
```

把以上目录映射保存为roots.json，再运行下面的命令。将view依次换成original、same_class_swap、no_visual。

```sh
python -m hudec --bundle bundle visual-requests \
  --protocol internal/low-pass --view same_class_swap \
  --image-roots roots.json --output requests.jsonl
```

每个目标有正反选项顺序。id和response_target_id始终是原目标，input_image_id记录实际输入的图片。固定donor map在同类别、同条件和同尺寸内做不同原图的双射，不读取人类反应。只以新图为预测目标或用新图的人类反应评分，会改变本诊断。总体每图等权正确率在这一双射下按构造不变，不能把它解释成模型不用图片。

## 去视觉适配器的真实要求

no_visual请求保留图片路径，并附model_intervention标记。标记本身不会执行遮罩，推理适配器必须在融合后、语言模型入口将所有视觉token向量置零，保留文字、序列长度、位置与attention。不能换成黑图、删除图片或删token。

```python
from hudec.visual import zero_visual_content
with zero_visual_content(model) as check:
    scores = your_uncached_forward_pass()
```

该hook与本项目GPU正式验收的实现逐字相同，只对Qwen3.5和LFM2.5两族的四个checkpoint验证过。其他架构需要核实等价的融合入口，不支持的接口会直接报错。新模型不能未经验证就复用一个固定输出到所有图。当前76份权重均用8张来源验证图片、两种选项顺序验证同结构去视觉输出一致，才扩回全部目标；8图检查没有代替正式目标评分。

## 输入自己的概率文件

复制一份config，保留protocol和prediction_views结构，将三个view中各角色路径改为自己的npz。路径可相对bundle根目录或使用绝对路径。四个必要角色为before_base、before_decision、after_base、after_decision。如果提供正确答案控制，correct_base和correct_decision须在三个视图中成对提供。每份文件按原目标id对齐并含16类来源已校准、正反顺序平均后的log概率，格式沿用PREDICTIONS.md。

visual-score只需NumPy，不加载图片、模型、PyTorch或GPU。--point-only用于快速点估计检查，正式结果保留默认2000次区间。报告保留不可定义字段，不删除不利结果。区间条件于训练种子、固定来源温度和donor map，不包含重新训练或重新抽donor的不确定性。

## 解释范围

同类换图检验类别与条件内的逐图对应，去视觉检验对保留序列结构而移除融合内容的敏感性。它们都使用原图的人类反应，不是人对被替换或去视觉输入的实测反应。输入可能陌生，答案倾向和固定校准也会影响输出。该协议不能单独定位内部视觉机制，也不等于一个新训练架构。新案例、公开发布和跨框架模型推理的状态分别说明，不以案例数量代替独立实验数量。
