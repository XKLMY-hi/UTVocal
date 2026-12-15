# 日语乐谱生成声学轨迹

## 这条路径能验证什么

给一段单声部日语乐谱，用[起音模型](articulation.md)估计辅音起点和韵腹起点，用[音高模型](tuning-pilot.md)估计绝对 F0，再从乐谱和预测时间生成每 5 ms 一帧的能量、周期强度、32 点包络、12 个频带的相对能量和 4 段谱平坦度。最后用 48 kHz 周期激励和随机残差合成。运行时无须查询目标发音的录音、相位或局部 Z。音高可以单独替换，声学通道按原谱保留，支持五条[表情曲线](v2-expression.md)。

[训练代码](../experiments/train_acoustic.py)使用[语料说明](v2-corpus.md)中的 NIT SONG070 F001 子集，作者为名古屋工业大学计算机科学系和 HTS Working Group。沿用音高实验的 19 首训练、6 首验证、6 首测试。训练目标来自 V2.1 分析。每个音符只取第一个韵腹的声母和韵母，保留原谱时长。输入不含实测的边界、周期性、音量或 F0。评测把整首歌补齐或裁到已有分析帧对应的长度。声学模型仅有一位歌手。编解码预训练读过这个人的全部 31 首歌。此处的留出指乐谱模型的跨曲目测试。

## 冻结选择

对照用训练集预测时间下的音素状态均值。声学模型预测相对均值的修正。两个独立模型均训练 2,400 步，种子 2802。逐帧 MLP 有 28,178 个参数，取第 2,400 步。加时间卷积的模型有 179,858 个参数，取第 1,800 步。预先按歌曲等权计算能量误差 / 8、包络误差 / 6、频带误差 / 8、周期强度误差 / 0.25 的平均值，越低越好。各误差使用真实录音和谱面确定的分母。该分数是研发用代理量，不代表听感。

[两模型合成器](../utvocal/performance.py)默认采用 `sharp`。将两个模型的修正取均值，能量、包络、频带乘 0.85、0.70、0.65，平坦度保持平均预测。对周期强度 q 取 3q²−2q³。默认的 `noise` 用预测频带能量调制随机残差，复用 V2.1 合成器的固定变换与周期激励。此分支不调用神经残差网络，不依赖查询录音。另一个 `zero` 分支将全零 Z 送入冻结的神经解码器。两者默认随机种子均为 421。

[诊断实验](../experiments/acoustic_diagnostics.py)给出两个五选一指标。各元音的训练模板分别有 585、346、324、147、467 个稳定窗口。固定模板取所有音区的均值。分音区模板按谱面半音差高斯加权，标准差 2 半音，权重另加 0.003。实测与生成使用相同窗口和训练模板。真实韵腹中心 60% 取最多 100 ms，要求至少 40 ms，所有帧周期强度 ≥0.8 且 RMS ≥0.008。生成侧静音、清音或平局算失败。元音 MAE 对 32 点包络先去均值再比较，按歌曲等权。五选一按窗口计数。

| 验证集方法 | 综合误差 ↓ | 元音 MAE dB ↓ | 固定模板 /652 | 分音区模板 /652 |
| --- | ---: | ---: | ---: | ---: |
| 真实录音 | 0 | 0 | 614 | 635 |
| 均值，控制帧 | 0.8188 | 3.286 | 650 | 649 |
| MLP，控制帧 | 0.6767 | 2.582 | 613 | 640 |
| 时间卷积，控制帧 | 0.6800 | 2.564 | 627 | 646 |
| 合并修正，控制帧 | 0.6607 | 2.584 | 634 | 649 |
| 均值，合成后重测 | 0.7870 | 3.523 | 645 | 647 |
| MLP，合成后重测 | 0.6885 | 2.876 | 599 | 625 |
| 时间卷积，合成后重测 | 0.6959 | 2.824 | 611 | 638 |
| 合并修正，合成后重测 | 0.6808 | 2.901 | 618 | 646 |
| 合并修正，零 Z 重测 | 0.6848 | 2.922 | 619 | 647 |

均值法接近分类模板，容易得到比原唱还高的分类命中。MIDI ≥72 的 64 个验证元音中，原唱由固定模板的 47 个升到分音区的 60 个，合并修正的波形由 42 个升到 63 个。分音区检索缓解部分偏差，仍须保留固定模板、对真实录音的距离和生成后重测。不能以逼近均值为唯一目标。

独立时域基频计在音符两端都避开 80 ms，以 50 ms 窗每 10 ms 测一次，和指定音高曲线比较，±50 音分命中。全部 20,281 窗均纳入。另按原唱相同窗口内是否连续 10 帧周期强度 ≥0.8 且 RMS >0.008 分组。合并修正加随机残差命中 19,109 个，连续稳定的 17,050 窗中命中 16,753 个。零 Z 命中 19,192 个，但稳定窗内八度误差从 4 个升到 11 个。固定均值法在全部窗口上命中 20,267 个，也在原唱无持续发声的弱段保持周期信号。此项单独优化会掩盖起音和收尾错误。

测试前锁定上面的 `sharp/noise` 和均值对照，保留逐帧与时间卷积的控制帧误差。冻结模型摘要如下。

- MLP 为 `8a4d4fce5c10f27ca38405a347b042797dc2e550061876d9c1d9edb58009e4f1`。
- 时间卷积为 `ec76a778b2e066bec172653b77076254b915464113e68cfa53d5374651ecb539`。
- V2.1 试验解码器为 `9f5fe35b250903719d99bde9b29b8ff061d884219b6ccfa73e6c985af143b08c`。

## 留出歌曲

使用提交 `8494bae` 中的冻结选择。对 020、022、023、030、045、063 六首歌，合成后重测的综合误差全部低于均值基线。020 依然最难，误差 1.052。均值基线为 1.127。

| 测试集方法 | 综合误差 ↓ | 元音 MAE dB ↓ | 固定模板 /702 | 分音区模板 /702 |
| --- | ---: | ---: | ---: | ---: |
| 真实录音 | 0 | 0 | 659 | 667 |
| 均值，控制帧 | 0.8493 | 3.375 | 678 | 682 |
| MLP，控制帧 | 0.6770 | 2.644 | 649 | 678 |
| 时间卷积，控制帧 | 0.6840 | 2.652 | 656 | 676 |
| 合并修正，控制帧 | 0.6677 | 2.702 | 658 | 681 |
| 均值，合成后重测 | 0.8206 | 3.637 | 671 | 681 |
| 合并修正，合成后重测 | 0.6927 | 3.117 | 650 | 680 |

合成后重测，能量误差从 8.80 降至 6.63 dB，包络从 4.34 降至 3.94 dB，频带从 7.83 降至 6.83 dB，周期强度从 0.120 降至 0.108。固定模板下生成波形的 52 处元音错误中，25 处为 /i/ 被判成 /e/，改用分音区模板后这 25 处都判为 /i/。两种模板下均有 9 处拒判。高音区 123 窗，分音区模板对原唱只命中 93，合成后却命中 122，说明分类得分还会受到个体变化幅度的影响。

时域测得全部 25,813 窗内命中 24,955 个，852 个未测出 F0，2 个八度错误。连续稳定窗命中 22,279/22,591，失败的 312 窗都未测出 F0。真实录音全程较弱的窗口仍命中 1,098/1,563，存在过度持续发声。这里比较的是指定曲线与独立重测结果。曲线和原唱具体演唱处理的差异另见[音高实验](tuning-pilot.md)。

## 复现

先按[起音](articulation.md)、[音高](tuning-pilot.md)和[编解码](pretrain.md)说明准备分析帧与模型。下列命令使用新目录名，最后三条需在冻结选择后单独执行。V2.1 数值研究使用 `recipes/pilot23_200x64.json`。

~~~powershell
$prior = @("--data","data/performance23","--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
python experiments/train_acoustic.py @prior --framewise --out outputs/performance/frameA
python experiments/train_acoustic.py @prior --out outputs/performance/temporalA
$pair = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt","--checkpoint","outputs/v2/pilot23_200x64/best.pt")
python experiments/acoustic_diagnostics.py @prior @pair --split valid --render typical frame temporal guard sharp --out outputs/performance/valid-score.json
python experiments/acoustic_diagnostics.py @prior @pair --split valid --arms guard sharp --render guard sharp --textures zero --out outputs/performance/valid-zero.json
python experiments/train_acoustic.py @prior --frozen outputs/performance/frameA/acoustic.pt --out outputs/performance/frameTest
python experiments/train_acoustic.py @prior --frozen outputs/performance/temporalA/acoustic.pt --out outputs/performance/temporalTest
python experiments/acoustic_diagnostics.py @prior @pair --split test --arms typical frame temporal sharp --render typical sharp --out outputs/performance/test-score.json
~~~
