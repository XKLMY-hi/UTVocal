# 同元音、同音高的紧张度与张力检查

用户定义的张力是亮度和冲劲，声带紧张度是松弛到挤压的质感。现有[两条控制](voice-quality.md)分别改谱倾斜与低次谐波。这里检验两个问题。它们能否分别改变预定的声学指标，以及指标能否区分真人的不同发声。指标不可直接解释为喉部生理测量。

使用 Polina Proutskova (2012) 的 [Phonation Modes Dataset](https://osf.io/pa3ha/)，按[作者的说明](https://osf.io/download/3whbj/)限本地非商业研究，CC BY-NC-SA。整个语料未参与模型拟合。只记录聚合结果，音频、个人特征和压缩包不进版本库或远程训练包。

## 实唱对照

[读取和配对](../experiments/phonation_pairs.py)检查原档哈希、文件名、PCM 和重复录次。一位演唱者，九种元音，MIDI 57–79。909 个 96 kHz 24 位单声道 WAV 中，825 个无后缀文件作主样本，84 个重复录次另计。每段转为 48 kHz 并选取能量中心附近的 320 ms。按元音和标称音高配对，两段实测音高都在谱面 ±100 音分内且彼此相差不超过 50 音分。保留作者原始条件名。

表中是后一种发声减前一种的配对中位变化，单位为 dB。H1−H2 是第一与第二谐波的相对强度，未消除声道共振。远离谐波的能量比例见[测量实现](../experiments/voice_qualities.py)。

| 起点 → 目标 | 通过数 / 共有 | H1−H2 | 亮度 | 远离谐波 | H1−H2 降低数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| neutral → breathy | 204 / 207 | +2.20 | −9.45 | +7.87 | 87 |
| neutral → flow | 114 / 128 | −9.82 | +7.35 | +2.76 | 106 |
| neutral → pressed | 129 / 139 | −12.24 | +8.83 | −5.22 | 121 |
| neutral → pressedta | 130 / 144 | −8.28 | +8.32 | −2.15 | 112 |
| flow → pressed | 107 / 126 | −0.53 | +1.85 | −7.11 | 60 |

- 固定降低 5 dB 的假设在 neutral → pressed 上使 H1−H2 绝对误差从 16.42 降至 12.81 dB。把配对阈值缩到 25 音分，89 对中 81 对 H1−H2 仍下降。不过 A 的中位变化仅 −4.28 dB，I 达 −36.39 dB。22 组同条件 neutral 重录之间也有 5.84 dB 平均绝对差。
- 换成 flow → pressed 时，同一假设将误差从 4.44 增至 6.27 dB，只有 33 对受益。远离谐波的能量比例却有 100/107 对下降。不能依赖一个值区分这两种发声。对高音和元音的依赖也要分开测。

## 固定控制的完整波形

[重合成对照](../experiments/phonation_wave.py)对起点的声学控制生成残差和高频，不用目标声音做输入。比较 9 种设置。相同片段内只改表情，复用显式 F0、生成的残差与种子。对输出再测量，与相应的真实目标比较。元音以起点发声的邻近音符作九选一模板，不含同一个音符。下表为 neutral → pressed 的 129 对。真实目标也只有 118/129 通过这套元音识别。

| 曲线 | H1−H2 变化 dB | 亮度变化 dB | H1−H2 误差 dB | 亮度误差 dB | 元音命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 0 | 0 | 16.26 | 10.60 | 119 |
| 紧张度 +1 | −4.99 | 0.00 | 12.40 | 10.60 | 115 |
| 张力 +1 | 0.00 | +3.02 | 16.25 | 7.88 | 115 |
| 两者 +1 | −5.00 | +3.02 | 12.40 | 7.88 | 113 |

在 neutral → breathy 的 204 对上，单独开启气声 +1 后，远离谐波的能量比例误差由 23.81 降到 6.39 dB，亮度误差由 8.79 升到 9.02 dB。现有合成基线在这个频段偏干净。结论限于该演唱者和这套度量。保留两个独立可编辑的参数，暂不将某个真人发声标签硬编码为固定组合。缺少多人的独立配对监督，尚不能验证用户期望的挤压感。

~~~powershell
python -u experiments/phonation_pairs.py --archive data/eval-phonation/ND357A_24bit_cut_ALL.zip --out outputs/check/phonation-A.json
python -u experiments/phonation_wave.py --archive data/eval-phonation/ND357A_24bit_cut_ALL.zip --audit outputs/check/phonation-A.json --checkpoint outputs/v2/continued/best.pt --code-model outputs/latent/main/flow/predictor.pt --upper-model outputs/latent/main/power/upper.pt --device cpu --out outputs/check/phonation-wave-A.json
~~~
