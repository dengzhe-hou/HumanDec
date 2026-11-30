# 接入一个新模型

这条路径从固定模型的原始选项分数开始，完成来源验证温度拟合、正反选项顺序平均、固定测试集预测和四指标评分。每次运行对应一个来源折和一个已选定的 checkpoint。不会训练模型，也不在外部测试答案上调参。

## 先运行不用 GPU 的完整例子

在评测包根目录安装，然后回放已经保存的 Qwen 原始读出。

```sh
python -m pip install .
python examples/run_new_model.py \
  --bundle bundle \
  --protocol internal/low-pass \
  --protocol external/low-pass/full \
  --protocol external/low-pass/source_nonoverlap \
  --adapter replay_adapter:Adapter \
  --adapter-config examples/configs/replay.json \
  --image-roots examples/configs/image_roots.json \
  --model-name recorded-qwen-human \
  --reference-case common-selection/internal/low-pass/qwen_untrained-fixed \
  --reference-case common-selection/external/low-pass/full/qwen_untrained-fixed \
  --reference-case common-selection/external/low-pass/source_nonoverlap/qwen_untrained-fixed \
  --output-dir results/replay

```

例子覆盖1662张来源验证图、1280张留出图和4800张独立实验图。外部去重视图使用其固定子集。它回放已有完整训练的未校准分数，不加载模型、不读取图片、不产生新科学结果。配置里的图片根目录可以在回放时保持示例值。

已完成的输出目录不能覆盖，请为下一次运行换一个输出目录。

打开 results/replay/REPORT.md 阅读结果。calibration.json 记录来源验证温度，predictions 保存每个协议的概率，reports 保存完整四指标和配对区间，raw_scores.npz 保留两种选项顺序的原始分数。所有反向、不确定和未定义结果均保留。

## 换成真实的本地模型

按照 DATA_SOURCES.md 自行准备合法取得的原数据。把 examples/configs/image_roots.json 的两个目录改成实际位置，把 examples/configs/qwen.json 的 model_path 和 device 改成已在本地、已分配设备上的 Qwen3.5 或 Intern-Decision 权重。适配器不自动下载。

保留上面命令的协议和评分参数，将适配器与配置改成下面两项，并使用新的模型名和输出目录。

```sh
--adapter qwen_adapter:Adapter \
--adapter-config examples/configs/qwen.json

```

在本项目复用原训练环境时，需要保留原有的 Torchvision 兼容目录。独立安装时请使用与 PyTorch 匹配的 Torchvision。缺少这项依赖会在处理器加载阶段明确报错，不改用另一套图片处理方式。

这个原生示例复用 reference_training 中保存的 Intern 请求编译器，读取决策标记之前最后一个位置的16个合法选项符号，使用原 processor、BF16 和 SDPA。Qwen 与 Intern 使用相同提示和读出。只接受单图群体选择。历史条件继续使用已有的 trial 级接口，没有被替换。

评分器与回放例子只依赖 NumPy。原生适配器另需兼容 Qwen3.5 的 PyTorch、Transformers、Torchvision 和 Pillow。训练时分开保存的 LoRA 参数需要先按原训练实现恢复，或者提供合并后的完整 HF checkpoint。这个示例不自动猜测模型架构或恢复不同格式的训练断点。

本次验收包含原始分数全量回放、来源温度恢复、固定协议四指标与2000次配对区间、原生提示和选项 token 与既有实现的一致性。本次已完成Qwen／Intern各16张真实图片、正反选项顺序的GPU读出检查，与旧实现的最大绝对差均为0。作业在Pro6000上分配144秒，已释放。没有新增全量GPU模型评测，不能把接口验收写成新模型正式成绩。

## 接其他模型只需实现一个函数

在 examples 下新建自己的适配器模块，实现 Adapter.score。输入是一个不含当前人类答案的请求，返回该次显示顺序下的16个有限原始分数。不要预先做来源温度缩放、两序平均或只返回一个生成答案。

```python
class Adapter:
    def __init__(self, model_path, device):
        self.model = load_your_local_model(model_path, device)

    def score(self, row):
        request = row["request"]
        displayed_categories = row["categories"]
        return score_all_categories(self.model, request, displayed_categories)

```

这里 load_your_local_model 和 score_all_categories 是新模型自己的加载与读出，完整可运行实现可直接看 qwen_adapter.py。命令中换成自己的模块名和构造参数即可。模型只能看到 row 的 id、order、categories 和 request，来源验证的人类计数由评分流程持有。

所有模型在来源验证集拟合固定61点温度网格，测试沿用该温度。两种顺序先映射回统一16类，再平均概率。若读出改成完整答案序列似然、改变提示或图像处理，需如实记录这些差异，不能自动视作与论文原生读出的直接对照。

## 比较微调前后

这个入口评测一个固定 checkpoint。要检验决策模型的起点优势是否经过微调保留，分别保存底座和决策模型在微调前后的四份预测，再运行 PAIRED_CHANGE.md 中的现有脚本。四份预测必须来自同一协议，来源校准固定，报告全部四指标和直接配对的前后变化。

模型效果、训练设置和外部迁移仍是不同问题。一个总分不替代这些对照。当前套件仍为内部复核版，尚未公开发布。
