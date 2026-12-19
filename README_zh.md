# ELM-CPT 工程活体材料领域持续预训练

[英文首页](README.md) · [复现命令](docs/reproduce.md) · [数据说明](data/README.md)

项目保留文献级 V1 修正版和分段增强 V2。两版均基于 Qwen3.5-9B-Base，V2 从原始底座独立训练。发布目录只带 V2 训练文件。小规模试验、服务器账号、密钥、权重和旧版训练数据均不进入 Git。

## 文件结构

| 目录 | 内容与用途 |
|---|---|
| [src](src/) | V1 修正版与 V2 切片、33 张任务卡、合成、修复和装箱程序 |
| [training](training/) | 双卡 LoRA 训练入口和分块损失插件 |
| [data](data/) | 数据清单、结构终审报告、哈希及下方下载的四份数据 |
| [evaluation](evaluation/) | blind.jsonl 含 693 道题，gold.jsonl 含答案和证据。另有出题、推理和评分程序 |
| [results](results/) | base、v1、r2、v2 四个 JSONL 分别对应原始底座、V1 首轮、V1 二轮、V2 首轮，每份 693 条回答 |
| [docs](docs/) | 环境、训练和评测复现指南 |

## 下载 V2 数据

[直接下载数据包](https://github.com/zlong928/ELM-CPT/releases/download/v2.0/ELM-CPT-Dataset-v2.0.zip)，解压到仓库根目录。也可以在克隆后的目录运行以下命令。

```sh
gh release download v2.0 -p ELM-CPT-Dataset-v2.0.zip
unzip -n ELM-CPT-Dataset-v2.0.zip
python check.py
```

- train_packed_4096_v2.jsonl 是唯一训练输入，共 14,886 条。
- val_ppl_9b.jsonl 为 630 条训练期验证文本。
- qa_accepted.jsonl 保存 22,410 条已纳入训练的问答，避免重复混入。
- lineage.jsonl 与训练文件逐行对应，记录来源单元及 token 数。

## 复算评测

无需 GPU 或训练包。在仓库根目录用 Python 3.10 以上版本运行，按 id 对齐题目与预测。

```sh
python evaluation/score.py results/base.jsonl results/v1.jsonl results/r2.jsonl results/v2.jsonl
```

## 如何审阅

1. 查看 [训练记录](results/training.json) 和 [分组评测结果](results/metrics.json)。各组字段是计数，分母为 n。
2. 用 evaluation/score.py 对四份预测重新计分。最后一个文件为比较目标。
3. 如有模型权重，可重新推理。训练和语料重建相互独立，无需重新调用合成服务即可使用现有数据训练。

693 道题来自 259 篇论文。592 道按关键词标为领域相关，其余 101 道为相邻领域。论断题三类各 130 道。允许单独的 0 表示证据不足时，V2 在 343 道领域论断题上比 V1 首轮高 5.25 个百分点，与 Base 差异的置信区间包含零。短答和比较题仍由 Base 领先。严格证据格式合规率为零，应结合输出样例阅读结果。

题库由模型生成并交叉复答，未逐题专家审核。公开答案将使题库失去保密性，后续使用须排除训练污染。请查阅[使用说明](NOTICE.md)。
