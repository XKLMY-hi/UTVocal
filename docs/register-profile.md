# 用多音阶声库预测没录过的音区

[单音阶预处理](bank-transfer.md)可以从四五个 80 ms 元音拟合偏移。不过同一声库换参考音阶后，合成元音和音色会变。这里把同一种发声方式的多层参考放到同一份本地文件。允许渲染时完全没有目标音阶或目标 CV 的录音。

## 使用

~~~powershell
$models = @("--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
$acoustic = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt")
$codec = "outputs/v2/continued/best.pt"
$keys = @("--register-suffix","_B3","--register-suffix","_D#4","--register-suffix","_G4","--register-suffix","_B4")
python -m utvocal profile data/tyc outputs/registers.json @models @acoustic @keys
python -m utvocal score-plan examples/sora.ust outputs/pitch-plan.json @models
python -m utvocal score-render examples/sora.ust outputs/check.json @models @acoustic --checkpoint $codec --profile outputs/registers.json --pitch outputs/pitch-plan.json --expressions examples/sora.expression.json
~~~

- 例中只选[つくよみちゃんUTAU音源（CV.夢前黎）](v2-corpus.md)的四层普通音阶，排除强弱、明暗等风格层。每个后缀独立取样。重复的录音指纹或完全相同的测量音阶中心不能重复计票。选择同角色、同唱法的音阶由使用者决定，程序无法仅凭文件名判定。
- 每层用稳定片段的实测 MIDI 中位数定位。上述例子得到 59.07、62.90、66.72、70.94。用同一对声学模型分别估计频率伸缩、对比度和各元音谱差。个人音色文件保留每层来源指纹，按私有数据管理。
- [渲染](../utvocal/registers.py)针对每个谱面音符，在相邻层的**预测对数包络**之间按半音距离线性插值，超出范围只取最近层。先求逐帧修正，再用 35 ms 三角窗平滑。音区选择依据谱面，颤音、弯音和手绘音高不会触发换层。移调谱面时会换层。
- 声库只在预处理阶段打开。旧版单层文件可以直接加载。多层文件使用独立格式。实测四层资料经过保存、重载、自动调教和五表情加唱法渲染，得到 240,000 个 48 kHz 采样点。没有用试听评价。

## 留出整档音高

[交叉验证](../experiments/register_holdout_score.py)先固定查询。对每个发声设置轮流移除目标音阶的全部参考。五参考组每个剩余音阶保留五个元音。四参考组还在所有剩余层里去掉目标元音，实测音区中位数也重新计算。另有两个独立对照，分别是没有参考、只用目标音阶的独立孤立元音。后者不属于跨音区成绩。

1. [wik_wav 的 LEM](https://huggingface.co/datasets/wik-wav/lem-singing-corpus/tree/b0abb62885d662d718af017afff75cea94f4fff8) 使用 CC BY 4.0 日语自然录音。三种发声设置各七档、五元音，共 105 个查询。每档支持集和查询集按文件分开。参考和评测窗口沿用[前一轮实验](bank-transfer.md)。
2. つくよみちゃん四档普通声库。另取 220 条 CV，按音阶和元音平均 11 条独立 CV 的稳定谱形，构成 20 个参考目标。这里预测固定元音的音色，无法验证辅音是否正确。
3. 固定普通孤立元音乐谱和目标 F0，比较最近单层、全部等权、相邻线性、全部按四半音标准差的高斯核加权。以 32 个中心化包络点平均绝对误差、同音阶元音五选一及适用时发声设置三选一评分。弱周期和并列计错。波形版本另测每条中心 80 ms 的 8 个音高位置。固定录音多次使用，不增加独立表演者人数。

~~~powershell
# 与 LEM 实验相同，需要 PyArrow
python experiments/register_holdout_score.py @models @acoustic --tyc data/tyc --lem data/raw/lem/train.parquet --checkpoint $codec --device cuda --out outputs/register-holdout.json
~~~

## 96,000 步训练结束后，用验证集最佳的第 94,000 步解码

下表每格依次列出 LEM 平均误差（dB）、元音命中数、设置命中数，再列出つくよみちゃん平均误差（dB）和元音命中数。误差越低越好。

| 每层参考 | 方法 | LEM dB | 元音 /105 | 设置 /105 | 声库 dB | 元音 /20 |
|---|---|---:|---:|---:|---:|---:|
| 0 | 通用声学模型 | 6.528 | 73 | 35 | 9.859 | 5 |
| 4 | 最近层 | 4.973 | 67 | 51 | 4.583 | 18 |
| 4 | 等权 | 4.884 | 69 | 49 | 4.493 | 18 |
| 4 | 线性 | 4.964 | 64 | 53 | 4.461 | 18 |
| 4 | 高斯 | 4.893 | 66 | 51 | 4.455 | 18 |
| 4 | 有目标音阶 | 4.765 | 70 | 53 | 4.179 | 18 |
| 5 | 最近层 | 3.940 | 97 | 84 | 4.361 | 17 |
| 5 | 等权 | 3.827 | 94 | 82 | 3.840 | 19 |
| 5 | 线性 | 3.825 | 98 | 81 | 3.854 | 17 |
| 5 | 高斯 | 3.751 | 97 | 82 | 3.758 | 18 |
| 5 | 有目标音阶 | 3.122 | 104 | 97 | 3.270 | 20 |

所有 11 个条件下，两组音高分别保持 840/840 和 160/160，未见八度错误。每条内的八个时间点高度相关。没有改变谱面的实验不能独立证明任意转调都不泄漏音色。

- 五元音齐全时，线性方法在 LEM 内部五档从 3.719 降到 3.558 dB，71/75 变为 72/75，设置从 65/75 降到 62/75。在声库中间两档从 4.278 降到 3.265 dB，两个方法都命中 10/10。两侧边界按设计回退到最近层，不能外推没录过的极端音区。
- 高斯平均的全组谱误差最低。保留线性作为精确命中已录层、区间外不外推的编辑器默认策略。当前证据不足以把某一个核视为普遍最佳。
- 缺少目标元音时 LEM 命中从五参考线性的 98 降到 64，甚至低于通用模型的 73。解码前线性为 98 和 69。**最大的损失已经出现在声学包络预测阶段**。增加其他音阶同一批四元音的数量无法保证补齐缺失元音，后续应单列缺失元音、跨歌手和跨音区三种检验。
