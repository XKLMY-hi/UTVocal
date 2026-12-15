# 在一张显卡上预训练 48 kHz 可编辑编解码器

本阶段从随机初始化学习非周期成分、纹理和高频细节的编码与重建。周期激励跟随独立音高曲线。优化器不读取 UST、角色标签、私人声库或原版引擎输出。完整歌声模型还需要参考音色、发音、唱法和乐谱到声学控制的训练。

## 配方与算力

[正式配方](../recipes/pretrain.json)采用 192 宽的 3 层编码器与 6 层解码器，2,061,571 个可训练参数。每 20 ms 包含四个 64 维残差向量，声学控制每 5 ms 一帧。固定版本 utvocal.analysis.v2.1 选择局部最优的周期候选。验证时使用相位锚点和最高频带功率校正。

批量 12，裁片 48 个块即 0.96 秒，每步抽取 11.52 秒。96,000 步共抽取 307.2 小时，其中有重复取样。训练使用约 6.79 小时可用录音与合成材质。AdamW，峰值学习率 0.0008，1,200 步线性预热，余弦下降至 0.00008。每 1,000 步保存续训状态，每 2,000 步在固定的 4 个验证来源各取 48 个裁片。先按来源等权，再对歌声和程序材质两域等权。保留最低验证损失对应的权重。

在目标机器先测吞吐。训练可用单张 CUDA 显卡及 FP32。CPU 可运行连通性验证。准备 Python 3.12 环境，先安装与显卡匹配的 PyTorch 2.7.1，再安装 [requirements.txt](../requirements.txt)。在项目根或解包后的根目录运行。已核验的本机平台为 Windows x64，Linux 和其他驱动组合需要各自验证。以下命令均使用新目录，已有输出不覆盖。

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python experiments/benchmark_train.py --recipe recipes/pretrain.json --device cuda --steps 60 --warmup 10 --out outputs/bench.json
~~~

计时包括真实的损失、反向传播、参数更新和 CPU 到设备拷贝。用合成输入，排除读盘与写检查点。查看 mean_s、p95_s、peak_allocated、peak_reserved、train_hours_no_io 与 validation_hours_estimate。真实耗时要再计数据准备、完整性哈希、写盘和启动。显存不足可先测 --microbatch 6，这将批量减半并将梯度累积加倍。它是独立实验，实际训练也要另存配方。修改批量会改变随机裁片顺序。原配方不需要 BF16。

## 无联网、无歌手录音的连通性验证

~~~sh
python experiments/prepare_corpus.py --synthetic-only --takes 1 --out smoke/audio
python experiments/prepare_features.py --data smoke/audio --out smoke/frames --workers 1
python experiments/audit_corpus.py --data smoke/audio --features smoke/frames --blocks 16 --smoke --out smoke/audit.json
python experiments/pretrain.py --recipe recipes/smoke.json --data smoke/audio --features smoke/frames --device cpu --stop-after 12 --out smoke/one --log-every 4
python experiments/pretrain.py --recipe recipes/smoke.json --data smoke/audio --features smoke/frames --device cpu --resume smoke/one/resume.pt --out smoke/two --log-every 4
python experiments/review_pretrain.py smoke/two --audit smoke/audit.json --out smoke/checked.json
~~~

期望恢复到第 24 步，complete、local_code_matches、audit_checked 均为真。此配方只验证训练、验证、文件落盘与恢复。

## 重建数据

[下载器](../experiments/fetch_corpus.py)只读取以下公开数据。不要传输开发机的整个 data 或 outputs。它们可能还含有私人评测录音、历史研究资料和可还原音色的特征。

- Julia Wilkins、Prem Seetharaman、Alison Wahl、Bryan Pardo 的 [VocalSet 1.1](https://zenodo.org/records/1442513)，用 FULL 目录，按人划分。许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- Lami 的 [Lux Japanese Speech Corpus](https://huggingface.co/datasets/Lami/Lux-Japanese-Speech-Corpus/tree/3f8a7c0922bb078bff2b2b596053acbea74a2e41)，只取原始 ITA 子集，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 名古屋工业大学与 HTS Working Group 的 [NIT SONG070 F001 演示包](https://hts.sp.nitech.ac.jp/archives/2.3/HTS-demo_NIT-SONG070-F001.tar.bz2)，只读数据部分。Copyright © 2004–2015 Nagoya Institute of Technology, Department of Computer Science。数据按随包 data/COPYING 的 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 标记。
- [项目程序生成的材质](../utvocal/pretrain/materials.py)。先按材质族分组，再生成训练、验证和测试例子。

预处理包括单声道混合、重采样、截齐为 20 ms 整块、归一化、提取控制、分段与训练增益扰动。三份录音来源共约 2.51 GB，处理后 PCM 与帧分别约 6.91、1.52 GB，另需环境、临时文件和检查点空间。一次干净重建建议至少留 16 GB 可用空间，环境另计。实际分发时须保留来源、许可、修改说明并核对发布范围。

~~~sh
python experiments/fetch_corpus.py all --out data/raw
python experiments/prepare_corpus.py --raw data/raw --with-nitech --takes 64 --out data/v22_corpus
python experiments/prepare_features.py --data data/v22_corpus --out data/v23_features --workers 3 --analysis utvocal.analysis.v2.1
python experiments/audit_corpus.py --data data/v22_corpus --features data/v23_features --blocks 48 --out outputs/audit.json
python experiments/crop_coverage.py --data data/v22_corpus --recipe recipes/pretrain.json --at 2000 8000 24000 48000 --out outputs/coverage.json
~~~

应有 4,480 条、7,192,920 个声学帧，排除训练中重削波的 7 条后有 3,152 条训练输入。检查 32 个来源的声学重放、有效半秒窗、跨组重复、文件哈希和训练域覆盖。覆盖率按 20 ms 位置统计。完全一致的对齐窗可以被检出，近似重复仍需额外核查。正式测试分组仅做完整性检查，在候选冻结之前不参与选型。

## 先跑完整验证周期，再续训

~~~sh
python experiments/pretrain.py --recipe recipes/pretrain.json --data data/v22_corpus --features data/v23_features --device cuda --out outputs/first --stop-after 2000
python experiments/review_pretrain.py outputs/first --audit outputs/audit.json --out outputs/first/review.json
~~~

先检查 step 与 latest_validated 均为 2,000，local_code_matches 和 audit_checked 为真。此时 complete 为假。检查 warnings、验证损失、静音和峰值。浮点瞬时峰值可能超过 1，导出定点音频前需要整体增益保护。检查是否优于清空 Z 的控制、是否出现非有限值、数据等待是否成为瓶颈。按实测的 projection.estimated_remaining_hours 估算剩余计算。需要时给 review_pretrain.py 传 --hourly 和自行确定的每小时单价，结果仅为估算。

~~~sh
python experiments/pretrain.py --recipe recipes/pretrain.json --data data/v22_corpus --features data/v23_features --device cuda --resume outputs/first/resume.pt --out outputs/continued
python experiments/review_pretrain.py outputs/continued --audit outputs/audit.json --out outputs/continued/review.json
~~~

--stop-after 用绝对步数，不改变学习率曲线。只在新的目录中恢复。resume.pt 含当前模型、优化器、验证历史和此前的最佳权重。只有 best.pt 和 last.pt 是可供 V2 推理的权重。复核器重新检查日志、家族聚合、最佳步数、优化器步数和权重对应关系。将 run.json、summary.json、validation.json、train.jsonl、review.json 和本次数据审计结果与权重一起保留。只加载可信来源的检查点。重建的浮点结果可能随数学库变化，断点要求训练代码、数据清单、特征清单与配方一致。

## 可选的独立训练包

在完整仓库先提交要使用的配方和代码，再运行以下命令。打包只接受指定的 Git 文件。不会收集未跟踪文件、声库、训练数据、现有模型、绝对路径配置或工作目录下其他项目。

~~~sh
python experiments/bundle_pretrain.py build --profile pretrain outputs/utvocal-pretrain.zip
python experiments/bundle_pretrain.py verify outputs/utvocal-pretrain.zip --extract outputs/kit-check
~~~

记录打印的 SHA-256，并在另一台机器上通过独立可信渠道核对。包内清单能发现意外改变，不能证明来源可信。解包后重新下载公开数据或使用本机核验过的同版本公开原始包。
