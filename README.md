# ReChorus 快速使用指南
> SelfGNN 模型复现代码作者：吕添健，熊维超

- **环境**：Python ≥ 3.10，numpy>=1.26
- **数据**：仓库已包含预处理好的 Grocery_and_Gourmet_Food 与 MovieLens_1M（Top-K 任务）。

## 运行单个模型

在仓库根目录执行，例如使用 LightGCN：

```bash
python src/main.py --model_name LightGCN --dataset Grocery_and_Gourmet_Food --gpu 0 --epoch 100 --batch_size 8192 --emb_size 64
```

- 想用 CPU：`--gpu -1`
- 其它模型：SASRec、SelfGNN 等，只需替换 `--model_name` 并按需补充超参。
- 训练与评估日志保存在 log/，模型文件在 model/。

## 批量跑基线（run_exp.py）

[run_exp.py](run_exp.py) 已预设 SelfGNN、SASRec、LightGCN 在两个数据集上的对比。

```bash
python run_exp.py
```

- 可在脚本内修改 MODELS/DATASETS/COMMON_ARGS/MODEL_ARGS 以增删模型或调参。
- 日志输出到 log/，模型输出到 model/。
- 仓库中已包含一次实验所得的数据，参数按run_exp.py预设。

## 结果汇总与可视化（analyze_results.py）

[analyze_results.py](analyze_results.py) 会遍历 log/ 下最新的日志文件，抽取 HR@10 与 NDCG@10，生成汇总表与分组柱状图：

```bash
python analyze_results.py
```

- 生成目录：results/
	- [results/summary_table.md](results/summary_table.md)：Markdown 表格（含相对 LightGCN 的提升百分比）。
	- 数据集分图：results/{Dataset}_results.png
- 若仅想刷新图或表，直接重跑脚本即可（会覆盖同名输出）。

## 常见修改

- 提升精度：在 run_exp.py 或命令行调大 `epoch`、合适的 `batch_size` 与学习率。
- 只评估：使用 main.py 默认流程会在训练结束自动评估，无需额外步骤。
- 增加数据集：按照 data/README.md 的格式准备 train/dev/test，再将名称添加到脚本或命令参数中。
