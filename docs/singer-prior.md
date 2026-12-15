# 跨歌手的元音补全与唱法提示

这轮只预测 32 点对数谱包络形状。输出不含基频、音量、时序、相位和残差。研究目标是固定音高、元音和唱法后，把参考里有用的角色差异保留下来。原声库换采样后仍可能有房间和链路差异，见[设备对照](recording-channel.md)。

## 样本与划分

采用 Julia Wilkins、Prem Seetharaman、Alison Wahl、Bryan Pardo 的 [VocalSet 1.1](https://zenodo.org/records/1442513)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。基于[已固定的音频清单](v2-corpus.md)和 [V2.1 特征](pretrain.md)，截取 80 ms 稳定段，汇总中心化包络、相对频带和频谱平坦度。本试验只用包络。全部尺寸和代码版本见本地报告的 `proof`。没有把其他声库、录音设备对照或编辑器素材用于拟合。

- 13 名训练歌手的 1,519 个源文件给出 8,271 条观测。另两名验证歌手的 237 个源文件给出 1,278 条观测。五名保留歌手单独建表。先按表演者划分，训练与保留表的来源哈希必须互斥。
- 每源文件在 MIDI 42 到 84 的每个三半音档最多一票。要求稳定段周期强度不低于 0.85，实测中位音高距锚点小于 150 音分，段内跨度不超过 100 音分。锚点相同不保证真实 F0 相同。一个文件能覆盖多档，不能把投票或遮蔽组合当成独立样本。
- 参考只用琶音的 slow/fast × piano/forte，称为普通组。目标是独立文件的音阶。每名歌手每种条件按元音和音档先平均。目标允许普通组、straight、belt、breathy、vibrato。原始标签不说明怒音和假声，稳态包络也不测颤音轨迹。
- 对同一个目标，参考音档不能与之相同，至少要有两个来源音档可互换。主面板先要求完整五元音以保证可比性。给 1 至 4 种参考时，遍历所有不含目标元音的组合。给 5 种时有同元音的独立参考。额外的单文件实验每元音每档只用一个文件的一段 80 ms，按文件哈希选取，按实测 F0 去基线，允许隐藏元音根本不存在。
- 按歌手等权。身份排名在相同元音、目标音档、唱法与数据集性别分组内，统计自己的实测谱形胜过训练组干扰者的比例。另在同组保留歌手两两之间互换参考，比较正确/错误配对的平均距离，平手计半胜。元音命中率在该歌手同音档同模式的真实五元音中取最近者。这些指标不代表听众判断。

## 从参考到预测

导入时每个元音的中心化包络减去该元音在来源音高的群体基线，再除以 0.14。多个音区先在同一元音内平均。仅保留五行偏差和存在掩码，缺行强制清零。全局特征是已观测行的均值，局部特征是目标行，缺失时为零。查询时给定目标音符、元音、模式。群体基线、增益、网络都只用该折训练歌手拟合。推理接口见 [SingerPrior](../utvocal/singer_prior.py)。

1. `population` 仅预测目标条件的群体平均。以宽度为两半音的高斯核平滑。每个歌手的贡献封顶，避免单人录制密度主导。
2. `additive` 在群体上加 0.6 倍全局差异。`scalar` 根据参考个数和目标是否存在，拟合全局、局部两个增益。线性方程使用枚举遮蔽的精确二阶矩。
3. `learned` 在上述两个增益上学习修正。稠密网络有 17,824 个参数。共享频率滤波器只有 184 个可训练参数，另存基线和增益。后者在各频点预测四个系数，乘以全局和局部差异及其相对平滑曲线的细节。所有差异同时翻转时，修正量必须反号。滤波器只区分普通和额外模式，具体唱法由目标群体基线提供。
4. 来源音区校正用每个元音的音档效应与训练歌手截距一起拟合。二阶差分、歌手截距和相对原基线的平方惩罚分别为 0.5、0.3、0.2。拟合后丢弃歌手截距，只存音档曲线。这样可减少高低音档换了一批人导致的偏差。目标音档维持原群体平滑。
5. 一致性项对同一目标、同一参考元音集合、两个不同来源音档的预测差做平滑 L1 惩罚。取值过大会抹去身份。输出包络按峰值归零，动态范围限于 80 dB。误差计算再减去各自通道均值，与响度无关。

## 候选冻结

两名验证歌手上，给四元音时密集网络把 MAE 从 4.440 降到 3.762 dB，身份胜率由 54.4% 到 76.4%。在训练组内部按歌手做三折后，这个优势消失。每折固定 1,200 步，不用折内留出的歌手选择停止时间。下表汇总 13 名歌手各自留出一次的结果，属于模型开发证据。来源波动按固定目标、频道对不同来源档求总体标准差再平均。

| 四种参考，目标缺失 | MAE dB ↓ | 来源波动 dB ↓ | 元音命中 ↑ | 身份胜率 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 群体平滑加双增益 | 4.144 | 1.349 | 72.0% | 60.7% |
| 稠密网络，一致性 0.25 | 4.526 | 1.525 | 69.6% | 52.2% |
| 稠密网络，配对频轴拉伸 ±0.22 八度，一致性 0.25 | 4.233 | 1.469 | 71.5% | 56.8% |
| 共享滤波器，一致性 0 | 4.114 | 1.310 | 71.6% | 61.6% |
| 共享滤波器，一致性 0.75 | 4.419 | 0.519 | 71.7% | 47.0% |
| 只校正来源，加双增益 | 4.065 | 1.177 | 71.6% | 60.8% |
| 只校正来源，共享滤波器，一致性 0.035 | 4.045 | 1.109 | 71.6% | 60.7% |
| 同时校正两侧，共享滤波器，一致性 0.035 | 4.048 | 1.413 | 69.4% | 67.0% |

保留一个折中版本用于五名保留歌手验证。只校正来源，一致性 0.035，宽度 12，随机种子 1939。固定 1,600 步训练计划，按两名验证歌手缺一个元音的 MAE 加 0.2 倍来源波动选择第 600 步。种子 1939、4181、11021 的验证 MAE 依次为 4.317、4.326、4.323 dB。选第一颗种子，不集成。四种参考主指标与五种全参考、单文件、跨档平均、两两换人、唱法和音高探针一起报告。后续不得用保留组结果调参后再称独立验证。

本次 `outputs/singer/chosen/singer.pt` 的 SHA-256 为 `d96b5e8f4ee21852d0f0dac26594ecef85aa44ea3062538b7e14f693479554ea`。公开代码不附录音和权重。

## 复现

沿用[首次预训练准备流程](pretrain.md)创建语料和特征。输出使用新目录和新文件。

~~~powershell
python experiments/singer_data.py --data data/v22_corpus --features data/v23_features --out outputs/study/dev.json
$inputSet = "outputs/study/dev.json"
python experiments/singer_crossfit.py --data $inputSet --out outputs/study/dense.json
python experiments/singer_crossfit.py --data $inputSet --out outputs/study/dense-warp.json --stretch 0.22
python experiments/singer_crossfit.py --data $inputSet --out outputs/study/filter.json --encoder filter --width 12
python experiments/singer_crossfit.py --data $inputSet --out outputs/study/source.json --encoder filter --width 12 --center source --consistency 0 .035 .1
python experiments/singer_crossfit.py --data $inputSet --out outputs/study/both.json --encoder filter --width 12 --center both --consistency 0 .035 .1
python experiments/train_singer.py --data $inputSet --out outputs/study/chosen --encoder filter --width 12 --center source --consistency .035
$weights = "outputs/study/chosen/singer.pt"
python experiments/singer_probe.py --data $inputSet --frozen $weights --out outputs/study/dev-probe.json
python experiments/singer_data.py --data data/v22_corpus --features data/v23_features --out outputs/study/reserved.json --reserved
$testSet = "outputs/study/reserved.json"
python experiments/train_singer.py --data $inputSet --frozen $weights --reserved $testSet --out outputs/study/test
python experiments/singer_probe.py --data $inputSet --frozen $weights --reserved $testSet --out outputs/study/test-probe.json
~~~
