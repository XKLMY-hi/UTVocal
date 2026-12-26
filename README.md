# UTVocal 2.1

[3.0 研究进展](https://github.com/XKLMY-hi/UTVocal/tree/master/docs/gen3) · [MIT 许可证](LICENSE)

本分支保留 2.1 的公开框架与示例。UTVocal 的原创代码和随附技术文档采用 MIT 许可证。试听音频、乐谱、声库、角色、音色参数、训练材料及模型权重不在这项授权内。第三方材料沿用各自的使用条款。

**原生兼容 UTAU 声库的神经歌声合成引擎**　·　Neural singing synthesis for Japanese UTAU voicebanks

UTVocal 目前支持日语 UTAU 声库。通用歌声模型独立训练，导入新声库时无需针对该声库重新训练或微调模型。

导入时，引擎结合 WAV 录音和原音设定（`oto.ini`）提取音色与咬字特征，保存为音色参数。合成时，演唱专家根据乐谱和歌词生成调教，通用歌声模型结合调教与音色参数生成歌声。完成导入后，渲染无需再读取声库原始录音。

[昇腾训练报告](docs/gen21/README.md) · [二代框架与示例](https://github.com/XKLMY-hi/UTVocal/tree/codex/gen2) · [验证曲线](docs/gen21/ascend.svg) · [原创乐谱](docs/gen21/asakaze.ust)

**单张昇腾 910B2 完成 24,000 步训练。** 本轮更新了 48 kHz 神经波形生成器。2.1 将声库音色、演唱调教和歌声生成分开，换声线时可以沿用同一份调教，改一颗音的音高也能保留原来的声线选择。

## 试听《朝の風》

[**▶ 01　基础音色**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-plain.wav)　·　[**▶ 02　换音色**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-clear.wav)　·　[**▶ 03　加表情**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-phrase.wav)

[**▶ 04　桃音モモ · Momo Soft**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-momo-soft.wav)　·　[**▶ 05　重音テト · Kasane Teto**](https://raw.githubusercontent.com/XKLMY-hi/UTVocal/master/docs/gen21/asakaze-teto.wav)

> **04、05 仅用于推理试听。** [桃音モモ Soft](https://w.atwiki.jp/momonemomo/pages/39.html) 和 [重音テト](https://kasaneteto.jp/guideline/voice.html) 的 UTAU 声库仅提供音色参考。两套声库的录音和这两段合成音频均不参与 UTVocal 训练。这里只发布成品试听，不公开声库原始录音、音色参数或模型权重。
>
> **Demos 04 and 05 are for inference only.** Neither the UTAU voicebanks nor these renders are used to train UTVocal. Source recordings, timbre parameters and model weights are not distributed.

五版共用同一份原创乐谱和自动音高，每段 16.25 秒，48 kHz / 24 bit WAV，已匹配响度。对比 **01、04、05**，听同一条调教下的咬字和长音。再从第 8 秒对比 **02 和 03**，听同一音色下强弱和唱法的变化。持续元音仍有嗡鸣感，部分辅音偏弱。

克隆后用浏览器打开 `docs/gen21/listen.html`，按 **1–5** 原位切换，点击歌词可跳到对应乐句。

## 2.1 新架构

| 模块 | 如何工作 |
| --- | --- |
| 分层音色参数 | 导入时利用 OTO 提取元音、音区、力度和咬字差异。合成时直接读取编译后的音色参数。 |
| 独立演唱专家 | 从歌词和乐谱预测音高、发音时序与重音，允许预先生成调教、锁定局部曲线。 |
| 共享歌声模型 | 结合音色、调教和表情，预测整句声学轨迹，支持逐音符切换或混合声线。 |
| 48 kHz 波形生成器 | 用连续基频驱动周期激励，分别预测周期声与噪声的滤波响应，输出干声。 |

[训练报告](docs/gen21/README.md)记录了昇腾算子适配、验证方法和本地速度。验证综合误差从 **1.105355** 降至 **0.623862**。已有调教时，五秒乐句热启动合成中位数为 GTX 1050 Ti **0.135 秒**、双线程 CPU **0.744 秒**。

![UTVocal 2.1 在昇腾 910B2 上的验证综合误差全程与后段放大图](docs/gen21/ascend.svg)

> **公开范围**　提供脱敏框架、程序生成输入的训练示例、音频算子自检、汇总曲线和试听。二代训练集与模型权重均未发布。公开示例可验证接口与训练流程，无法直接生成上面的试听。

## 运行 2.1 公开示例

使用 Python 3.10 或更新版本。在独立环境中先配置适合设备的 PyTorch，再运行以下命令。

```shell
git clone --single-branch --branch codex/gen2 https://github.com/XKLMY-hi/UTVocal.git UTVocal-gen2
cd UTVocal-gen2
python -m pip install -r requirements.txt
python -m examples.gen2_score
python -m examples.gen21_adapter
python -m examples.gen21_train --device cpu
python -m unittest discover -s tests -p "test_gen2*.py"
```

[声学训练示例](examples/gen21_train.py)用程序生成音符、频谱和两个音色条件，对 [SingingModel](utvocal/gen2/singing.py) 执行 24 次更新，检查有效发声区域的损失、梯度及收敛方向。它不读取录音，也不写出模型文件。示例在本地 CPU 与 CUDA 上验证。上面的 24,000 步报告记录的是实际波形生成器的训练。

### 昇腾音频算子自检

[独立检查程序](examples/audio_device_check.py)用生成信号对照频谱变换、逆变换、重叠相加及梯度，并在内存中测试一次优化器更新与恢复。程序自带 PyTorch 实数计算路径。在已配置匹配的 CANN 和 `torch_npu` 环境中运行第二条命令。

```shell
python -I examples/audio_device_check.py --device cpu --path real
python -I examples/audio_device_check.py --device npu --path real
```

检查通过时，输出中的 `passed_paths` 包含 `real`。这里的计时仅覆盖音频算子。昇腾训练环境与五秒乐句的推理计时见[2.1 报告](docs/gen21/README.md)。

## 2.1 怎样利用 OTO

1. **在导入时读 OTO。** 宿主根据别名、切片边界、先行发声、重叠与辅音时间，定位可用的元音和清辅音。连续音的前一元音、实录音阶和已确认的力度各自保留。单独录制的带标签元音也可以通过 `Encoder.fit` 进入同一接口。
2. **保存一组固定大小的参数。** `Encoder.enroll` 汇总声线的共性，以及随元音、音区和发声力度变化的部分。`compile_color` 另外提取清辅音和连续音的发音差异。未录制的方向依赖共享先验，不能保证还原真实发音。只想保留某个音层或某条原音的特征时，可以单独编译它。
3. **按新谱演唱。** `SingingModel` 接收乐谱特征、演唱时钟对应的发音坐标和已编译的音色参数。它不需要 OTO、原音地址或逐音符检索。声线切换由编辑器给出的占比控制。合成时的辅音时长取自当前调教，原录音的先行发声时间不规定新谱的节奏。

运行 `python -m examples.gen21_adapter` 可验证两种来源使用同一接口。示例只切换第二个音符的声线，检查第一个音符的参数和整句的能量、周期性预测保持不变。局部重唱时，`retake.select` 选取谱面区间，`retake.merge` 仅在其中未锁定的帧内融合新音高。

## 一个音符，四个选择

在 A4 写下「ら」，设置弱唱，指定 C4 层的第二条录音，最后半拍再进入颤音。这里有四种独立的操作。

| 编辑动作 | 接口行为 |
| --- | --- |
| 改谱面音高 | 规划器根据相对音程重新计算连音，手动指定的原音仍可保留 |
| 选声线、音阶或某条原音 | 导入时验证发音和归属并编译成参数。指定项失效时返回错误 |
| 选 Low、Medium、High | 分别代表弱、中、强发声力度。未知的原音力度保留未知标记，音域与回放增益独立 |
| 写入音高或演唱动作 | 可以指定直音、颤音及其时间范围，手绘音高只覆盖锁定帧 |

## 导入和演唱规划

导入前，宿主把 OTO 的别名、原始采样位置、先行发声、重叠及辅音时间交给 `review.Entry`。用户可按批次把条目标为普通发音、尾息、换气或排除，再逐条修正。只有确认过的普通发音会进入音色提取。改了采样边界或标记后，旧的对应关系会失效。呼吸变体单独按声线和用途查找，不能从别名或乐句空隙自动触发。

`review.interval` 按录音自己的采样率将偏移和截断时间换算成左闭右开的区间。负截断表示从偏移处开始的长度。毫秒舍入造成的末端误差只有在仍落到同一采样边界时才可接受。宿主可给每个目录分别配置若干 `review.Group`，由 `review.suggest` 去掉指定的前后缀，再把剩余文本交给宿主的音节解析器。没有匹配的别名默认排除，多个分组同时匹配时要求人工确认。录制音阶和发声力度各有独立字段。

**独立演唱专家**读取日语音节、相对音程、时长、连断和乐句位置。它规划辅音起点、元音落点、前后音的衔接、音内走向、相对强度和颤音。输出采用 48 kHz 的采样时钟，每 5 毫秒记录一次相对 A4 的绝对音分值。用户可以另外指定演唱示范来影响自动颤音的使用倾向。证据不足时不会给出风格建议。

可以给 `Expert.propose` 传入 `timing_edits=[{"note": 0, "width_ms": 80, "landing_ms": 5}]`，让首音的辅音持续 80 毫秒，元音在谱面起点后 5 毫秒进入。只写时长会保留元音落点，只写落点会保留辅音时长。显式编辑先于前置时长、重音和呼吸可用区间的计算。纯元音不能凭空增加辅音，与相邻音符冲突的编辑会报错。

给定一段带谱示范，`Expert.observe` 用示范自己的乐谱和有声音高，分别统计长音颤音与短时音高变化。后者包括起音偏移、收音偏移、连音速度和提前量。调用 `Expert.propose` 时可以只传 `example=holds`，也可以同时传 `shape=statistics.suggest()`。形状建议只保留相对变化，证据少时向零收缩，不能把另一首歌的旋律写入当前乐谱。用户也能直接传入 `inflection.Shape`。手绘锁定在生成建议后执行。示范有时会改善大跳起音，也可能加重收尾偏差。

自动颤音可以按乐句或整段乐谱分配。若许多短句分别只有一个长音，逐句把半个名额四舍五入，可能导致句句都颤。给 `propose` 传入 `scope="score", density=0.5`，整段只取一次整。手动指定的直音和颤音不占自动名额。分块渲染时可先用 `select_holds` 汇总决策，再按原顺序分发给各段。

若用户另选了带谱演唱，`style.demonstration` 可以从其有声区的音高观测估计长音中颤音的出现比例、深度和速度。汇总结果仅包含计数和总量，可以传给 `propose` 的 `example`。专家在新乐谱上重新安排动作，用户的手动选择优先。没有示范时，仅凭乐谱运行。

## 旧版逐音符匹配接口

以下接口保留给已有工程和对照实验。2.1 的固定音色参数路径可以独立工作。

**分层音色**按声线、发音上下文、实录音阶、力度和具体片段保留证据。相同录音的多个片段共同分配影响。局部频谱、整体音色与同音区证据共同决定目标谱包络、相对频带功率和噪声平坦度。导入时可轮流隐藏原有音阶，再用剩余音阶估计补偿幅度。指定原音与目标音高、力度完全一致时，保留该原音的归一化频谱。

当原库没有力度标注时，`Voice.layers` 可以把起音与延音分开。起音保留对应音节和上下文，延音汇集同声线、同元音在目标音区的录音。两者在元音开始后渐变。改变力度时只加入相对中档的预测变化。手动指定原音或音阶时沿用用户选择。宿主可以分别显示这两段实际使用的原音标识。

清辅音使用单独的可选频谱。宿主在已确认的普通发音里标出可信的非周期区间，把每条原音的相对频谱交给 `Consonants`。例如，缺少「さ」时可以从同一声线的「す」借用 /s/ 的频谱，从「か」借用 /a/ 的频谱。每个来源都有独立标识。声线或音阶不匹配、钉住的原音缺少清辅音证据时，保留该部分原有的声学预测。混合时，缺少证据的那一路也保留自己的占比。清辅音轨只修改宿主标记的辅音帧，发音时序仍由演唱专家决定。

缺少某个音节时，自动模式先在所选声线与音阶范围内查找相同元音。整类元音都缺失时，默认报告缺失。宿主可以显式启用实验性补全模块，用范围内的其他元音推断目标，并把来源标为 `inferred_vowel`。其中 `RelativeVowels` 只迁移元音之间的频谱差异，把已有录音的共同特征保留下来。补全不会替代手动指定的原音。极少参考下，补全可能使最终音色偏差增大。

两条路径在宿主的声学预测阶段汇合。声线之间可以逐音符混合，调整目标时保留元音内部的变化。尾息和独立换气走显式事件轨。没有事件时，事件轨输出逐样本为零，也不会调用呼吸生成器。两类事件都不能占用正常发音或前置辅音的时间。

`conditioning.condition` 允许分别指定谱包络的混合量 `amount` 和相对频带功率、平坦度的混合量 `detail_amount`。两者都可以逐音符设置。省略后者时沿用前者。设为零的通道保留宿主原值，起音到延音的过渡和音符两端的渐变保持同步。

## 编辑元音内的强弱

发声力度会改变声线质感。另一路 `levels.Accents` 只负责相对响度。它利用音节、谱面相对音高、乐句位置和预计的元音边界，给出五个响度目标，位置在元音时长的 15%、32%、50%、68% 和 85%。完整乐谱可共用一个响度基准。短句分块渲染时可以沿用这组结果。

将 `accents` 传给 `Expert` 后，`proposal.accent(1, gain=1.0, slope=6.0)` 会返回一份新方案。第二个音的中心目标增加 1 dB，首点降低 2 dB，末点增加 4 dB。音高、声线和其余音符的目标不变。实际波形还会受到发音时长、上下文平滑和宿主限幅的影响。

### 给音符加唱法标记

宿主可以按音符编号或谱面音高范围指定发声质感。下例在 G4 到 A4 的音上使用一种质感，最后一个音进入后半段再用另一种质感。编号从零开始，具体名称由宿主映射。

```python
from utvocal.gen2.gestures import Gesture, by_key

keys = [60, 67, 69, 62]
flags = [*by_key(keys, 67, 69, choice=0, amount=0.8), Gesture(3, choice=1, start=0.5)]
```

`gestures.apply` 只改变指定窗口内的元音频谱。连续音高、增益和呼吸事件保持独立。指定原音的录制音高和手绘滑音都不会改变命中的音符。重叠标记需要宿主先消解。频谱变化能说明标记生效，特定唱法能否被人听出来需要另外检验。

### 可选声源调整

`Excitation` 根据当前帧的频谱和连续音高，分别给出周期声源和噪声源的频率增益。它在初始化时输出零增益变化。宿主用 `color` 在相位计算前调整两组滤波器，再处理用户表情。宿主应在休止、清辅音和呼吸事件关闭调整。`color` 保持两组滤波器的合计平方和，最终响度仍受声源和相位影响。增加谐波间能量可能损害部分高音的频谱还原，这一模块可以独立旁路。

显式调用 `Excitation.upper` 时，低频周期分量保持原样，高频周期调整减半。低频噪声随音高升高而逐渐衰减，高频噪声沿用预测值。这个选项在初始化时也会产生低频衰减。需要完全旁路时，向 `color` 传入 `amount=0`。

## 框架模块

[演唱规划示例](examples/gen2_score.py) 展示独立调教和原音选择。[2.1 音色示例](examples/gen21_adapter.py) 演示导入完成后如何用同一个声学模型合成不同声线的参数。

| 文件 | 用途 |
| --- | --- |
| [voiceprint.py](utvocal/gen2/voiceprint.py) · [articulation_color.py](utvocal/gen2/articulation_color.py) | 编译声线、音区、发声力度和发音参数 |
| [singing.py](utvocal/gen2/singing.py) · [retake.py](utvocal/gen2/retake.py) | 共享声学预测、逐音符混合与选区内音高修改 |
| [session.py](utvocal/gen2/session.py) | 分别准备演唱方案、声线和可编辑的音符目标 |
| [review.py](utvocal/gen2/review.py) | 核对原音用途、分组和特殊采样映射 |
| [bank.py](utvocal/gen2/bank.py) | 原音标识、上下文选择和本地参数重载 |
| [consonants.py](utvocal/gen2/consonants.py) | 清辅音的原音选择、混合和逐帧控制 |
| [timbre.py](utvocal/gen2/timbre.py) · [calibration.py](utvocal/gen2/calibration.py) | 音色推理与按声线校准 |
| [completion.py](utvocal/gen2/completion.py) | 可选的缺失元音补全和来源标记 |
| [effort.py](utvocal/gen2/effort.py) · [conditioning.py](utvocal/gen2/conditioning.py) | 可选的力度响应与逐帧声学调整 |
| [performer.py](utvocal/gen2/performer.py) · [diction.py](utvocal/gen2/diction.py) | 演唱曲线与音节时序 |
| [style.py](utvocal/gen2/style.py) · [events.py](utvocal/gen2/events.py) | 可选的风格建议和显式呼吸事件 |
| [gestures.py](utvocal/gen2/gestures.py) | 逐音符、音高范围和音内时间窗的唱法标记 |
| [inflection.py](utvocal/gen2/inflection.py) | 从示范归纳相对音高变化，调整起收与连音 |
| [levels.py](utvocal/gen2/levels.py) | 规划每个元音的相对响度，编辑重音和渐强渐弱 |
| [excitation.py](utvocal/gen2/excitation.py) | 可独立开关的周期与噪声源增益 |
| [register.py](utvocal/gen2/register.py) · [register_coverage.py](utvocal/gen2/register_coverage.py) | 根据元音内部的音区证据估计变化，检查覆盖范围 |
| [envelope_fit.py](utvocal/gen2/envelope_fit.py) · [resonance.py](utvocal/gen2/resonance.py) | 包络拟合和元音稳定区域保护 |
| [hold_selection.py](utvocal/gen2/hold_selection.py) · [vowel_completion.py](utvocal/gen2/vowel_completion.py) | 规划颤音分配，推断缺失元音的频谱差异 |

## 早期实验 · 音色与调教

下图记录较早的音色与音高实验。本轮波形生成器使用上面的昇腾验证曲线。

![分层音色与演唱音高的相对损失](docs/figures/gen2-convergence.svg)

两条路径的验证损失都在前段下降，随后趋平，优化损失仍在下降。继续延长同一次优化的收益有限。图中只展示归一化的相对趋势，各曲线的起点独立。不同任务的数值不能直接比较。

分开起音与延音有时会改变明暗，不同声线的变化方向可能相反。宿主可以保留按音节匹配的选项。清辅音频谱相似也不能单独证明咬字更清楚。目前仍要解决自动颤音偏多、录音稀疏时的力度推断和跨音区音色稳定性。损失曲线只能说明优化过程，还需要整句演唱、最终波形和听感对照来判断质量。

## 发音边界

[单调对齐](utvocal/gen2/alignment.py)根据逐帧发音分数、候选时间和时长约束，求出保持歌词顺序的最佳边界，并返回各候选位置的边缘概率。可用来提示需要人工复核的模糊位置。[穷举对照](tests/test_gen2_alignment.py)覆盖短句、单音及不可达时钟。
