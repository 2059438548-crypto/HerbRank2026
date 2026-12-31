# 中药处方推荐竞赛 2026

解压本项目，把课程原始压缩包 `Herb_Recommendation_2026.zip` 放到与 `run.py` 相同的目录。不要把本项目改名成数据压缩包。本项目不附课程数据、平台测试答案或基线工程。

## 生成提交文件

使用 Python 3.12，建议在独立虚拟环境中运行。安装两个依赖后，计算可离线进行，只用 CPU。

```bash
python -m pip install -r requirements.txt
python run.py --validate
python check.py
```

去掉 `--validate` 可跳过本地评估，三份预测完全相同。程序默认创建 `output`，并拒绝覆盖非空目录。也支持使用已经解压的原始数据目录。

```bash
python run.py --source ./Herb_Recommendation_2026 --out ./repeat
python check.py --source ./Herb_Recommendation_2026 --out ./repeat
```

`--source` 接收原始 ZIP 路径或直接含 `data`、`features` 的文件夹路径。压缩包读取只访问规定的数据和向量，不执行包中脚本。

## 文件用途

| 生成文件 | 用途 |
| --- | --- |
| output/submission.csv | 建议先提交的均衡版 |
| output/stable.csv | 不使用首字外推、频率迁移和额外主题的对照版 |
| output/transfer.csv | 加强编排假设和语义迁移的探索版，压力测试表现较弱 |
| output/manifest.json | 数据与预测 SHA-256 摘要 |
| output/validation.csv | 各划分的逐折得分及未见症状组合子集表现 |
| output/metrics.json | 每种划分按样本汇总的本地结果 |

一次只上传一份预测 CSV。按课件每天最多提交 5 次，给自己的实验留出次数。保持原文件与编码，勿经表格软件另存或人工改药。三份结果完全由同一脚本生成。先记录文件名和实际回分，再决定是否使用其他版本。不要把本项目压缩包、验证表或原始数据传到预测入口。

## 复现和提交代码

- `recommender.py` 实现特征、模型和排序，`themes.txt` 保存固定的语言模型语义特征。两者都应保留。
- `run.py` 负责数据校验、评估与 CSV 输出。每条记录的列表均按分数降序，打平时按药品 ID 升序。
- `check.py` 独立回读提交文件，对照 `reference` 下的实验摘要，并使用集合运算检查首个验证折的计分。跨平台浮点差异可能影响极少数名次，哈希不同时应核对环境。
- `EXPERIMENT.md` 是研究报告的技术素材，含方法、结果、局限和答辩检查点。课程平台另有报告模板，按模板整理并据实补充线上回分和个人工作。课程要求提交可复现代码链接，按课程规定设置访问范围。切勿向同学分发代码和预测文件。

本项目使用了 AI 辅助编程、实验设计、调试和固定文本特征生成。提交前请核对课程对 AI 辅助的具体要求，按实际情况披露。输出表示对教学数据中历史标签的预测，仅供课程评测。
