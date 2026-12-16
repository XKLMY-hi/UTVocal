# 两位日语歌手的联合声学预测

## 实验问题

同一条旋律、同一发音时间表，换掉几段元音参考，模型是否会跟着换人？如果遮掉所需元音、改用不同音阶或者改用预测时间表，结果还能保留多少？这个实验分三个层次检验。给定实唱边界和音符用于看声学上限。纯谱面实验只给音符、歌词、独立的训练录音参考。最后对相同谱面的完整 48 kHz 波形重测。当前只看数值，不能判断音质超越原版。

[联合数据](joint-data.md)里的 NIT 与 PJS 分别用 19 首和 70 首训练，计 447,132 帧，约 37.3 分钟。两人的验证集各 6 首和 15 首。首轮模型选择不读取第三位歌手 ACV-001。ACV 的音符是派生标注，外部实验仅用来评估给定边界和音符的声学预测。未用它训练权重。即便换人测试成功，也只有一位新的歌手，而且录音链路、语言熟练度和音域都会随歌手改变。

## 模型与拆分

- [音素时序](../utvocal/joint/sequence.py)输入当前与前后音素、相对时长、边界距离、相邻音程和名义音高。给定人工对齐时按音素时间与音符重叠量最大的音符选音区。跨多音符的长元音在此简化为一档。独立的最终 F0 曲线只进入振荡与波形合成部分。手动改 F0 不会重算谱面音区。
- [个人参考](../experiments/joint_examples.py)从训练歌曲中按整曲分四折，留掉查询歌曲所在整折，再从其他三折收集实测音高和元音包络。每个音档的每种元音等权。65% 用全部音阶，35% 随机取一档、每个元音只给一条最靠近中心音高的 80 ms 片段。用[谐波版的 160 维谱差](tract.md)做个人参数。日语共享先验也用过这两人的训练曲目，因此训练内四折隔离仅针对个人参考支路。验证和测试的共享先验与个人参考都只来自训练歌曲。
- [声学模型](../utvocal/joint/acoustics.py)使用 96 维隐藏层、5 个时间卷积块，卷积核 5，膨胀率为 1、2、4、8、16。以音素均值为基础，预测 200 Hz 相对声学轨迹。无参考组 `bare` 用普通均值。固定组 `fixed` 把元音基础谱替换为参考估计。条件组 `guided` 额外把个人谱差注入网络，辅音用全局均值。网络没有歌手编号。A 版允许将名义音高输入包络残差网络，B 版切断此直接连接。B 版仍通过参考谱、音程、时长等获得间接音区信息。
- [训练](../experiments/train_joint.py)使用 FP32、种子 5701、AdamW、初始目标学习率 0.0014，先升后降。批内两人各八个 0.96 秒裁窗，先选歌曲再选窗口。每步随机选择由步号和种子决定。共 3,500 步，相当于看过约 14.9 小时重复裁窗。每 500 步验证。保存最优权重与可继续的完整断点。合成数据上中断恢复与连续跑到第 4 步权重逐项相同。
- [验证指标](../experiments/joint_objective.py)先按歌曲、再按歌手等权，能量 MAE / 8 dB、周期强度 MAE / 0.25、中心化包络 MAE / 6 dB、频带能量 MAE / 8 dB 四项取均值，越低越好。分母由参考与音素标注决定。能量与周期强度覆盖所有非静音标签。包络只计参考周期强度至少 0.8 且 RMS 超过 0.008 的帧，频带要 RMS 超过 0.003。
- [独立元音检查](../experiments/joint_panel.py)用每个元音中心 60%，上限 100 ms，至少 40 ms 稳定有声。五选一模板从**评估分组内其余整首歌曲**构建，按目标音区加权，从不作为模型输入、参考或选权依据。发声失败和平局计错。均值模板有时会比真人更好分类，必须同时报告到真实表演的误差。

## 固定时序验证及模型选择

全部用同一张 GTX 1050 Ti 4 GB。耗时含准备与七轮逐曲验证。显存是 PyTorch 在训练段的已分配峰值，不包含驱动、桌面、其他进程或缓存池。主模型的训练段预留峰值为 156 MiB。本规模不需要为训练租卡。

| 实验 | 参数 | 最佳步数 | 验证综合误差 | NIT 元音误差 dB | PJS 元音误差 dB | 训练峰值 MiB | 用时 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bareA | 232,138 | 2,500 | 0.53461 | 2.749 | 3.599 | 79.4 | 125.7 |
| fixedA | 232,138 | 2,500 | 0.53335 | 2.621 | 3.499 | 79.4 | 145.0 |
| fixedB | 232,138 | 2,000 | 0.55039 | 2.928 | 3.835 | 79.5 | 139.7 |
| guidedA | 244,426 | 2,500 | 0.48787 | 2.582 | 3.377 | 82.6 | 137.8 |
| guidedB | 244,426 | 2,500 | 0.49518 | 2.665 | 3.564 | 82.6 | 150.0 |

选择 **guidedA 第 2,500 步**，本地权重哈希以 `e2bbaabd263b` 开头。与 bareA 相比，综合误差下降 8.7%。另一反例是只切断名义音高的直接连接，fixedB 和 guidedB 的综合误差分别高于 A 版。给模型正确的目标音高以预测谱形，与防止参考音高泄漏是两个不同的问题。

- 全参考的验证元音命中 654/664 和 394/413。去掉被查询元音的全部参考，分别为 642 和 390。真实录音用同一分类器得到 638 和 368。
- 两人各在 MIDI 60、63 附近取一组五元音参考，每组只给 400 ms。保持所有查询发音、时间与音高参数相同，比较用自己或另一人参考时哪一个更接近原唱。NIT 为 91.3%，PJS 为 86.7%。再限于查询音高 60 到 66，两人各为 96.2% 和 94.6%。表明模型用到了参考，但也可能已把两套录音条件识别成两个固定身份。
- 纯谱面对照沿用 NIT 的[起音](articulation.md)与[音高](tuning-pilot.md)预测器。NIT 用每个谱面事件的首个 CV，PJS 用 MIDI 音符与音序一致的 XML 歌词。PJS 验证剔除 016、064 两首音列不一致的歌曲，留下 13 首 500 音符。测试集 15 首 527 音符均有可用谱面。[转换程序](../experiments/joint_scores.py)把延长符归到当前元音，独立延长音符继承上个元音。词尾促音尚未单独合成，验证和测试各有 2、8 个。乐句时长由末音加 200 ms 得到，仅在评估环节补静音或截到真实录音长度。
- 冻结[纯谱面波形对照](../experiments/render_joint.py)的五条路径，保持同一套预测时间、基频与随机残差。比较原单歌手模型、给原模型五个元音做频率伸缩、联合无参考、guidedA 同样五个元音、guidedA 全部参考。少量参考固定在 MIDI 63 附近，各臂严格复用同五个 80 ms 片段。编辑器的快速声库预处理目标更接近这一设置。全参考提供了大量对齐歌曲中的元音，不能据此保证只导入五段素材时达到同等效果。

## 本地复核命令

先完成[日语语料](joint-data.md)和[元音谱差](tract.md)的准备。以下 PowerShell 命令在仓库根目录执行，训练输出目录与报告文件需要是新名称。同一台机器逐个训练，恢复中断的实验可以在同一条训练命令加 `--resume`。

~~~powershell
$root = "outputs/joint"
$data = @("--data", "data/joint-A", "--field", "$root/jpB/harmonic-0.5.json")
$run = @("--device", "cuda", "--steps", "3500", "--interval", "500")
python experiments/train_joint.py @data @run --mode bare --out "$root/bareA"
python experiments/train_joint.py @data @run --mode fixed --out "$root/fixedA"
python experiments/train_joint.py @data @run --mode fixed --block-register --out "$root/fixedB"
python experiments/train_joint.py @data @run --mode guided --block-register --out "$root/guidedB"
python experiments/train_joint.py @data @run --mode guided --out "$root/guidedA"
$all = @("--runs","$root/bareA","$root/fixedA","$root/fixedB","$root/guidedA","$root/guidedB")
python experiments/evaluate_joint.py @data @all --device cuda --split valid --out "$root/aligned-A-valid.json"
python experiments/evaluate_joint.py @data @all --device cuda --split test --external --valid "$root/aligned-A-valid.json" --out "$root/aligned-A-test.json"
~~~

独立谱面需要原始 PJS、[原版谱面声学实验](score-acoustic.md)的 NIT 数据和两个声学模型，并使用 [94,000 步的 48 kHz 检查点](pretrain-results.md)。波形实验用周期合成和固定随机残差，未使用流匹配或高频预测器。计分时分开统计目标、合成控制量与从 PCM 重新测得的结果。

~~~powershell
$source = @("--nit","data/performance23","--pjs","data/raw/pjs","--device","cuda")
$prior = @("--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
$old = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt")
$joint = @("--runs","$root/bareA","$root/fixedA","$root/guidedA","$root/guidedB")
$pcm = @("--checkpoint","outputs/v2/continued/best.pt","--render","original","warp","bareA/bare","guidedA/single","guidedA/full")
python experiments/render_joint.py @data @source @prior @old @joint @pcm --split valid --out "$root/pure-A-valid.json"
python experiments/render_joint.py @data @source @prior @old @joint @pcm --split test --valid "$root/pure-A-valid.json" --out "$root/pure-A-test.json"
~~~

## 整曲测试结果

在验证阶段固定权重和五种生成方式。以完整 48 kHz 波形重测，NIT 与 PJS 均使用独立乐谱。表中各格依次为综合误差、稳定元音包络误差（dB，按整曲等权）、元音命中数（按窗口计数）。每列的真实录音分别命中 640/703 和 309/351。原单人模型指本仓库的 NIT 预测器。与传统 UTAU 的对照另见[原版基准](original-utau.md)。

| 路径 | NIT 测试 6 首 / 703 元音 | PJS 测试 15 首 / 351 元音 |
| --- | ---: | ---: |
| 原单人模型 | 0.714 / 3.123 / 666 | 1.474 / 7.079 / 213 |
| 加入五元音频率伸缩 | 0.733 / 3.575 / 653 | 1.390 / 5.812 / 240 |
| 联合训练，不给参考 | 0.754 / 3.266 / 630 | 0.936 / 4.100 / 270 |
| guidedA，五段共 400 ms | 0.753 / 3.183 / 656 | 0.936 / 4.340 / 268 |
| guidedA，全参考 | 0.746 / 3.054 / 653 | 0.924 / 4.115 / 271 |

PJS 的 15 首都优于原单人模型，但把 PJS 纳入训练就已经取得大部分改善。联合无参考到全参考的变化为 −0.0119，15 首中有 13 首改善。NIT 全参考只在 6 首中的 2 首胜过原单人模型。PJS 从五段增加到全参考使谱误差降低了 0.225 dB。两套数据的歌手均参加过联合训练，这些对照只能评价换歌曲与加参考，不能证明少量采样足以还原新歌手。

### 第三位歌手的反例

ACV-001 取训练分组的录音作为个人参考，不更新权重。查询分组为四首不同歌曲的 81 个片段，使用实唱标注的音素边界及派生音符。真实录音在其余三首歌的分类模板上命中 1,037/1,293。以下是声学控制量的评估，未使用独立谱面，也未经过波形合成。

| 路径 | 稳定元音误差 dB | 元音命中 | 全部非静音标签音量误差 dB |
| --- | ---: | ---: | ---: |
| 无参考 bareA | 8.869 | 453 | 7.58 |
| 固定参考 fixedA | 5.191 | 1,185 | 7.61 |
| 固定参考 fixedB | 5.072 | 1,139 | 7.99 |
| 条件参考 guidedA | 5.971 | 962 | 11.03 |
| 条件参考 guidedB | 5.689 | 975 | 11.12 |

仅使用个人先验、关掉神经时序残差，元音谱误差甚至更低（4.993 dB，1,284 个命中）。此时每个名义音高上的元音近似一张固定模板，完全不体现连读。说明平均模板容易通过元音分类。训练歌手上的最优选择在新歌手上会抹掉一部分个人信息，还可能错误迁移另一位歌手的音量。应专门拿多个独立身份评估，并给网络更多歌手的发音条件。

### 音高命中会掩盖多唱

对 NIT 验证集，避开每个音符头尾各 80 ms 后，guidedA 全参考有 17,048/17,050 个稳定窗的 PCM 基频落在请求曲线 ±50 音分内。稳定指 50 ms 内每个 5 ms 帧的参考周期强度都在 0.8 以上，RMS 高于 0.008。另有 1,834 个窗口完全没有满足条件的帧。这里还能测到 1,821 个命中，原单人模型只有 1,054 个。

其中 1,754 个窗口全程很轻，1,816 个窗口两种独立的真实录音基频测量都无读数。1,375 个窗口的真实中心标签是换气，但谱面给出的首个 CV 一直延续到这里，预测时间表也把它标成元音。PJS 验证集 414 个弱窗中全程很轻的只有 47 个。需要分别计算稳定发声区的音准、该收声处的错误发声，以及对真实演唱音高的符合度。不能把要求曲线命中率直接当成演唱能力。

后续[混合时序与独立歌手约束](refinement.md)沿用这些测试分组做回归。以上结果已公开给研发使用，后续复测属于已看过的基准。
