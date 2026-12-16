# 从强弱唱对照学习力度曲线的谱形

原有的[力度曲线](v2-expression.md)改变总体电平和起音。这里额外学习强弱唱的频谱差异。只对联合声学模型的有调元音生效，参数由同一条 `effort` 曲线驱动，默认关闭。张力与声带紧张度仍然单独编辑。

## 配对和学习

使用 [VocalSet 1.1](https://zenodo.org/records/1442513)，作者 Julia Wilkins、Prem Seetharaman、Alison Wahl 和 Bryan Pardo，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。沿用[原始素材划分](v2-corpus.md)与[独立歌手实验](singer-prior.md)的观测数据。本次处理增加强弱配对、统计拟合和重合成。所有数值只表示这些材料上的声学结果。

[匹配](../experiments/effort_pairs.py)时要求歌手、元音、音阶或琶音练习、起始调、速度标记、三半音宽的音档相同。只替换文件名的 piano 或 forte 标记。各取原先选定的 80 ms 稳定窗，两侧实际中位 F0 相差不超过 50 音分。文件名无法确认的测量、无对应项的音档和音高不匹配对分开统计。同一对录音可以贡献多个音档，先按人分组。

| 分组 | 人数 | 文件对 | 可用音档对 | 两侧音差中位数，音分 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 13 | 482 | 1,999 | −0.98 |
| 验证 | 2 | 74 | 313 | −1.62 |
| 测试 | 5 | 168 | 718 | −0.95 |

[拟合](../experiments/fit_effort.py)的目标是强唱减弱唱。使用去增益的 32 点频谱包络和相对总电平的前 9 个频带，最高至 13 kHz。每人总权重相同，岭回归带 5 轮稳健重加权。仅在训练的 13 人中轮流留出一人。选择代价为包络绝对误差加四分之一频带绝对误差，按歌手等权。无变化为 7.088，常数 6.032，只用音域 5.979，只用元音 6.012，元音与音域相加 5.955，另加交互项 5.962。选中相加模型，13 人中 12 人的包络误差降低。

[推理表](../utvocal/joint/effort.py)只有 15 个音档 × 5 个元音 × 41 个差值。按书面 MIDI 插值，范围外钳到边界。保持原本的清浊、音高、总体电平、起音和频谱平坦度，修改的频带重新归一到原有总功率。忽略弱周期区，在发音边界渐变 30 ms。手绘音高不会重复决定用哪个音档。输入原先的力度曲线，显式的总增益仍由原有处理器负责。

## 独立歌手和实际波形

[波形实验](../experiments/effort_wave.py)以一方实测的声学量为输入，不给另一方的响度、基频或残差。每次取 240 ms 上下文，使用 Flow8、预测高次谐波和能量限制，在 48 kHz 重合成，重测中心 80 ms。依次做弱转强和强转弱，改动谱形时关闭输出增益，比较音色差异。原样线路也经过完全相同的重合成。每个条件、种子、音高与输入顺序固定。

**训练的完整幅度在验证歌手上过强。** 两位验证歌手的包络误差分别变化 +0.404 与 −0.343 dB。原样总代价 5.843，同时修改包络与频带为 5.890。随后在这两位验证歌手上[检查训练时的其他幅度](../experiments/calibrate_effort.py)，选择同时修改两项且只用一半幅度，代价 5.441。两人分别改善 0.181 与 0.354 dB。固定后再看五位测试歌手。

| 测试，歌手等权 | 原样 | 验证选定 | 仅包络全幅 | 两项全幅 |
| --- | ---: | ---: | ---: | ---: |
| 到目标强弱唱的平均谱差 dB ↓ | 5.926 | 5.311 | 5.129 | 5.061 |
| 相对频带误差 dB ↓ | 6.576 | 5.481 | 5.536 | 5.172 |
| 变化方向余弦 ↑ | 无变化 | 0.469 | 0.442 | 0.470 |
| 同元音同音区的身份配对分数 ↑ | 83.0% | 86.6% | 88.2% | 88.3% |
| 元音五选一，按窗口计数 /1,402 | 904 | 960 | 968 | 981 |
| 音高在 ±50 音分，按窗口计数 /1,436 | 1,436 | 1,436 | 1,434 | 1,434 |

- 每对正反两个方向相关，1,436 个窗口只来自 718 对。选定方法在 1,244 个窗口上有较小谱差。弱转强平均改善 0.648 dB，强转弱改善 0.581 dB。逐人改善 0.250 至 0.853 dB，逐元音也都有改善。重测总电平与原样的平均差约 0.001 dB。
- 元音模板来自同人的另一种练习、目标强弱档、相差至多一个音档，需要五类都具备。身份分数另按相同规则与其他同性别歌手配对。1,428 个窗口有可用身份对照，平局计半分。五位歌手中四人该项提高，一人从 92.5% 降至 91.2%。参考来自同一数据集，无法排除录音设备线索。
- 升八度用原调模板，选定方法的元音命中从原样的 795 升到 836/1,402。旧音高计两者都为 1,321/1,436，详见[扩大检测范围](pitch-range.md)。浮点波形保留超过 1 的峰值。
- 全幅在测试组降低更多谱差，但损失两个音高窗，且在验证歌手上有明显过冲。保留验证选定幅度。曲线中性点为零，−1 到 +1 共用一个校准后的强弱差值，单向从中性到端点只施加一半。

## 日语声库上的实际迁移

[跨资料对照](../experiments/bank_effort.py)使用[つくよみちゃんUTAU音源（CV.夢前黎）](v2-corpus.md)的普通、強、明三层，标称均为 G4。仅本机数值研究，未进入训练或选参。每层 5 个独立元音和 55 个 CV 均来自不同录音。通用曲线只用普通层的五段独立元音。另两组对照分别改用对应表情层的五段独立元音。以下全都只给谱面和相同的预推理音高。频谱变化以合成的普通版本为基准。电平和亮度是独立 CV 中间 80 ms 的中位变化，亮度取 2.3–5 kHz 与 120–1,200 Hz 的能量比。

| 条件 | 电平 dB | 亮度 dB | H1−H2 dB | 到強的谱差 dB ↓ | 到明的谱差 dB ↓ | 普通模板元音 /55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 中性 | 0 | 0 | 0 | 4.398 | 5.172 | 51 |
| 旧力度 +1 | +5.07 | 0.00 | 0.00 | 4.398 | 5.172 | 51 |
| 新力度 +1 | +5.07 | +2.20 | −0.84 | 4.371 | 5.277 | 50 |
| 新力度 −1 | −5.07 | −2.20 | +0.84 | 4.585 | 5.212 | 51 |
| 张力 +1 | +0.03 | +2.40 | 0.00 | 4.378 | 5.108 | 49 |
| 声带紧张度 +1 | 0.00 | 0.00 | −5.00 | 4.532 | 5.356 | 51 |
| 新力度、张力均 +1 | +5.10 | +4.24 | −0.84 | 4.533 | 5.364 | 49 |
| 新力度、紧张度均 +1 | +5.08 | +2.20 | −5.84 | 4.548 | 5.484 | 50 |
| 强声唱法 0.5 | 0.00 | +3.38 | −1.36 | 4.534 | 5.769 | 49 |
| 改用強层参考 | +0.86 | +3.41 | −2.62 | 4.965 | 6.152 | 49 |
| 改用明层参考 | −0.23 | +2.03 | +1.33 | 4.951 | 5.261 | 46 |

普通与強实测音高相差不超过 50 音分的 46 对，新力度 +1 使谱差从 4.546 降至 4.467 dB，变化方向余弦 0.275。普通与明相同限制的 45 对，张力 +1 从 5.327 降至 5.257 dB，方向余弦 0.243。换到日语 UTAU 后收益很小，力度和张力都会改变亮度。表情层由声库作者自行定义，不能当作纯粹的力度或张力标注，也不能依照 H1−H2 断言听感上的挤压程度，见[真实发声对照](voice-quality.md)。

全部 11 个条件的音高均为 440/440 窗命中。强力度叠加张力时浮点峰值达到 1.436。WAV 导出有整句峰值保护，常驻进程返回浮点样本，宿主混音和播放应留余量。

## 在预推理和编辑器中使用

`score-render` 和常驻进程加载的是[校准后的小表](../experiments/freeze_effort.py)，只接受 `--effort-model` 指定的表。预先生成的音高不需要修改。只给原有的表情 JSON 而不加载表时，结果保持旧逻辑。直接使用音源采样的路径未加这项处理。

使用[个人辅音](onset-memory.md)中的两份参数与同一条 5 秒示例。计时包括传入整个乐谱、可修改的音高、五条表情和试验唱法，以及传回完整 PCM。每种设备和采样率分别 30 次，不使用缓存波形。

| 设备 | 初始化与预热 | 预览 P95 | 48 kHz P50 / P95 | 转 44.1 kHz P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 6.64 s | 10 ms | 99 / 109 ms | 171 / 189 ms |
| i5-6400 | 5.21 s | 9 ms | 331 / 489 ms | 486 / 2,401 ms |

这轮 CPU 44.1 kHz 的最慢请求用了 6.75 秒。用相同配置重跑 30 次，48 和 44.1 kHz 的 P95 为 478、644 ms，最大为 510、754 ms。首次延迟突增的原因尚未定位。独立的 [UTvTU 程序集检查](local-worker.md)在两种设备上都通过末音升 100 音分的 55/55 窗、时轴和采样率检查。这里使用常驻进程加载同一套模型，检查的是音高编辑和宿主格式，未在编辑器界面中编辑力度或播放。

## 复算

沿用[声库评测](joint-bank.md)、[时序与声学模型](joint-timing.md)、[常驻进程](local-worker.md)、[音高](relative-pitch.md)和[辅音](onset-memory.md)中的路径。先准备 [VocalSet 特征及歌手观测](singer-prior.md)。模型选择依次使用训练人、验证人和冻结后的测试人。请使用新输出目录。

~~~powershell
$dirEffort = "outputs/effort"
python experiments/fit_effort.py --data data/v22_corpus --dev outputs/singer/dev.json --out "$dirEffort/A"
$fit = @("--model","$dirEffort/A/effort.json","--data","data/v22_corpus","--features","data/v23_features","--device","cpu") + $dec
$dev = @("--measurements","outputs/singer/dev.json") + $fit
python experiments/effort_wave.py @dev --out "$dirEffort/valid-A.json"
python experiments/calibrate_effort.py @dev --first "$dirEffort/valid-A.json" --out "$dirEffort/valid-B.json"
python experiments/freeze_effort.py --model "$dirEffort/A/effort.json" --valid "$dirEffort/valid-B.json" --out "$dirEffort/curve-B.json"
$effortTest = @("--first","$dirEffort/valid-A.json","--valid","$dirEffort/valid-B.json","--measurements","outputs/singer/reserved.json") + $fit
python experiments/calibrate_effort.py @effortTest --out "$dirEffort/test-B.json"
$eff = @("--effort-model","$dirEffort/curve-B.json")
python experiments/bank_effort.py @banks @newTime @revised @dec @eff --singer-prior outputs/singer/chosen/singer.pt --atlas outputs/joint/atlasA.json --device cuda --out "$dirEffort/bank-A.json"
python -m utvocal score-render examples/sora.ust "$dirEffort/score-effort.json" @newTime @revised @dec @models @curves @eff --profile "$folder/known.json" --anchor mean100 --device cpu --bound-energy --onset-profile "$folder/heads-tyc.json" --onset-strength 0.8 --pitch "$folder/preview-mem.json"
foreach ($device in "cuda","cpu") {
    python experiments/worker_probe.py @newTime @revised @dec @voices @models @curves @style @heads @eff --device $device --runs 30 --out "$folder/worker-$device-effort.json"
    python experiments/editor_probe.py @newTime @revised @dec @voices @models @style @heads @eff --device $device --host "$hostDir" --out "$folder/host-$device-effort.json"
}
~~~
