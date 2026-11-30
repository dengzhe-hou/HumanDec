# 接入已有评价框架

本包把概率输出和行为评分分开。模型或现有框架负责图片输入、原生提示和 16 类分数，本包负责固定目标、概率归并及原四项指标。

原生语义请求由 `Bundle.requests` 输出，群体协议有正反两种类别顺序，历史协议另外提供无历史、本人 4 条历史、匹配他人 4 条历史。传入图片根目录即可生成路径，不需要改写评分器。用法见 [输入输出示例](examples/PREDICTIONS.md)。

## lmms-eval 日志转换

目前实现 `import-lmms`，接受 multiple-choice 的选项 log-likelihood 日志。每条日志需要保留下面的字段，`hudec_categories` 必须是该次请求实际使用的 16 类顺序。

```json
{
  "doc": {
    "hudec_id": "目标编号",
    "hudec_order": "fwd",
    "hudec_categories": ["airplane", "bear", "bicycle", "bird", "boat", "bottle", "car", "cat", "chair", "clock", "dog", "elephant", "keyboard", "knife", "oven", "truck"]
  },
  "filtered_resps": [[-1.2, false], [-2.3, false]]
}
```

上例只展开两条响应以说明结构，实际必须有 16 条 `(loglikelihood, is_greedy)`，且每个目标同时有 `fwd` 与 `rev` 两条日志。转换器先恢复类别顺序，再用给定温度计算两序列平均概率。下面的 1.0 只是已在来源验证集选定温度的占位示例，不能替代实际校准。

```sh
python -m hudec --bundle bundle import-lmms \
  --samples lmms_samples.jsonl \
  --temperature 1.0 \
  --calibration-source source-validation \
  --output predictions.npz
```

该接口参考 [lmms-eval 的 Task 实现](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/api/task.py)。已通过类别重排、正反序列合并和拒绝纯生成答案的 CPU 格式检查。尚未提供并验证完整框架任务注册，也未做框架端到端 GPU 推理。

使用者的模型适配器仍需核对原生提示、选项分数和分词方式是否与目标比较一致。完整答案文本的序列似然与原实现的选项读出不能自动视作相同。只有生成答案的日志无法恢复 NLL，不能用一热答案代替概率。框架转换通过不等于与论文原读出逐项一致。


## 三种视觉输入检查

原图、同类换图、融合后视觉内容置零的请求与直接配对评分现已接入，覆盖9个群体协议，保留固定目标、来源温度、四指标和2000次配对区间。完整用法与限制见[三输入使用示例](examples/VISUAL_INPUTS.md)。新增504个案例复用已训练权重，不增加训练或新数据。个人历史协议保持原定义，不混入三输入人口模型检查。


## 本地新模型完整示例

[NEW_MODEL.md](examples/NEW_MODEL.md)将来源验证校准、两种选项顺序、全量协议覆盖和四指标报告连接起来。回放适配器用已有原始分数完成 CPU 验收，原生 Qwen／Intern 适配器提供实际图片前向实现并复用既有读出。该入口与 lmms-eval 日志转换相互独立，不等于已经完成 lmms-eval 的任务注册或端到端 GPU 推理。
