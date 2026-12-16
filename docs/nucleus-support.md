# 用其他 CV 的韵腹补充独立元音

[导入器](../utvocal/joint/nuclei.py)能从日语声库或标过发音的散采中提取韵腹。没有单独的「あいうえお」时，例如只有「か」「き」「く」等音节，也能建立小型音色参数。仍然需要有音高且足够稳定的韵腹，不能把这个流程用于无音高的材质。原有声库默认行为不变。

## 三种可选的参考

- `joint-profile --atlas ... --cv-pool syllables` 只用 CV。按日语假名查找 `- か` 这样的独立起音，缺少时查 `か`。不从连音内部猜发音。每份 WAV 在先行发声之后找[合格的稳定 80 ms](../utvocal/bank_timbre.py)。每个音区和元音最多贡献一个平均观测。
- `--cv-pool both` 把独立元音与 CV 的韵腹一起做[校准](spectral-calibration.md)。各自缺少元音时都能使用。若没有任何可用 CV，省略此选项。
- `--cv-pool balanced` 分别用独立元音和 CV 校准，再将两份 5 × 32 个系数等权平均。要求两组的有效元音种类相同。这样「あ」不会因有几十个「か」「さ」一类的额外韵腹而被压低到几十分之一的权重。

三项都支持 `--vowels` 筛选、`--note` 映射、`--suffix` 指定层以及 `--register-suffix` 合并同一声线的多音阶。与[辅音参数](onset-memory.md)相互独立。相同文件指纹不重复计入，分配到多个 CV 的录音跳过。即使只取 CV，也检查所选元音独立录音的指纹，避免 Chiaki 声库里「を」与「お」重复的问题。保留现有 160 个音色系数、5 个覆盖计数和共享模型指纹。合成不读取这些 WAV。指纹去重不能发现所有剪过或变换过的片段。

## 隔离整组辅音

[数值实验](../experiments/nucleus_support.py)继续使用[9 层声库](joint-bank.md)。每层有 5 个独立元音和 55 个 CV，所有 540 个文件指纹独立。轮流隐藏 k/s/n/m、t/h/r、g/z/b/p 中的一整组。对于每份目标 WAV，所有同组辅音的五个元音录音均不能用于导入。CV 参考有 35 或 40 条。另做严格的缺元音实验，额外排除当前目标元音的**所有来源**，只剩 4 个独立元音及 28 或 32 个 CV。每个目标在两种设置各计一次。

采用[新时序 clockB](joint-timing.md)、mean100、Flow8 和能量限制。每个条件合成完整的 48 kHz 波形。五选一使用与目标同辅音的五份真实录音，分母均为 495。音高编辑对同一份预推理结果加减 1,200 音分，仍然和原调模板相比。

| 目标元音参考 | 导入 | 原调谱差 dB ↓ | 原调比独立元音更近 | 原调命中 | 降八度命中 | 升八度命中 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 有 | 仅独立元音 | 4.731 | — | 456 | 454 | 378 |
| 有 | 仅 CV | 4.030 | 356 | 460 | 464 | 373 |
| 有 | 合并观测 | 4.039 | 366 | 467 | 471 | 375 |
| 有 | 等权平均 | 4.164 | 404 | 478 | 476 | 383 |
| 无 | 仅独立元音 | 5.226 | — | 421 | 421 | 333 |
| 无 | 仅 CV | 4.963 | 321 | 422 | 425 | 315 |
| 无 | 合并观测 | 4.964 | 329 | 421 | 425 | 318 |
| 无 | 等权平均 | 5.009 | 362 | 426 | 428 | 329 |

- 每个条件每档都有 3,960/3,960 个音高窗在目标 ±50 音分内。它们来自重复使用的稳定区域。完整元音参考时，等权平均使原调 /u/ 从 73 升至 89/99，/i/ 从 95 升至 96/99。普通四层 210 → 218/220，表情四层 192 → 205/220，独立 CV 声库 54 → 55/55。
- 严格缺元音时，等权平均对 /o/ 有益，原调从 79 到 85/99，对 /i/ 却从 70 变成 68/99。原调谱差在九层都下降，分类不总是改善。只有两位配音者。

## 升八度后为何 /i/ 的分数下降

[重测](../experiments/nucleus_octave.py)逐一复核上表原始判定与音高命中。改变的是评分模板。第二套候选使用隐藏的同一组内、去掉本行的其他两或三行，每个元音等权平均。确保候选来自没有参与导入的独立录音。按[目标谐波网格](pitch-gallery.md)分别对五个候选投影，所有投影都只用于分析，完全不改波形。

| +1,200 音分 | 同行原模板 | 同行投影 | 其他行原模板 | 其他行投影 | 其他行投影，理想控制 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 五元音，独立 | 378 | 417 | 411 | 466 | 463 |
| 五元音，等权 | 383 | 438 | 414 | 477 | 477 |
| 仅 /i/，独立 | 60 | 83 | 79 | 97 | 97 |
| 仅 /i/，等权 | 47 | 79 | 66 | 97 | 99 |
| 仅 /u/，独立 | 34 | 63 | 38 | 82 | 84 |
| 仅 /u/，等权 | 49 | 75 | 52 | 89 | 92 |
| 缺元音，独立 | 333 | 350 | 335 | 394 | 397 |
| 缺元音，等权 | 329 | 354 | 338 | 399 | 419 |

/i/ 的表面退步随测量方式变化。五元音等权比独立元音在同行原模板上少 13 次，在同行投影后少 4 次，在其他行投影后相同。缺元音时，等权的 /i/ 在其他行投影后仍只命中 57/99，低于同条件下理想投影的 73/99。不能把所有失败都归咎于模板。这些推算也不能替代同一人真实唱出的高音。

## 另一段真实演唱

[实唱复核](../experiments/paired_nuclei.py)沿用[同一配音者和转写](paired-original.md)，つくよみちゃんUTAU音源（CV.夢前黎）及 IrunaBara 的研究语料。夢前黎免费提供研发用声音素材。模型输出均为合成声音，数据和衍生音色只作本机内部研究。CLI 导入实际可见的全部独立 CV，检查读回的三个私人参数与实验内部估计逐数一致。四音阶使用 20 个独立元音和 444 个 CV，G4 有 5 和 111，另一声库 Chiaki 有 5 和 107。与上面每层 55 个 CV 的测试范围不同。

| 四音阶参考 | 实唱波形谱差 dB ↓ | 其中比仅独立更近 | 跨表演五选一 /152 | 真实边界的控制量反查 /152 |
| --- | ---: | ---: | ---: | ---: |
| 仅独立元音 | 6.532 | — | 131 | 90 |
| 仅 CV | 6.404 | 92 | 127 | 83 |
| 合并观测 | 6.399 | 92 | 128 | 83 |
| 等权平均 | 6.409 | 103 | 130 | 88 |

四音阶等权的两个表演分组分别 32/47 和 71/105 个元音谱差较小，但 /u/ 只有 2/10，/a/ 在反查中仍有 36/71 个更接近合成 /u/。逆向检查用真实音素边界加预测控制量逐个替换元音。没有使用真实边界来改善表中的转写波形。单 G4 等权的谱差也下降，6.903 → 6.697 dB，跨表演命中从 116 变成 113。每个生成方案 152/152 个音高窗在 ±50 音分内。**导入更多参考能降低某些距离，但尚未证明可以普遍提高元音辨识度。**

## 复算

使用[声库路径](joint-bank.md)、[联合时序](joint-timing.md)、[个人输出目录](local-worker.md)、[同人实唱及其原版基准](paired-original.md)和[短时变化](paired-motion.md)的变量。先准备独立元音的原版基准。私人参数文件不提交。

~~~powershell
$field = @("--field","outputs/joint/jpB/harmonic-0.5.json","--atlas","outputs/joint/atlasA.json")
python -m utvocal joint-profile data/tyc "$folder/pool-all-balanced.json" @field --cv-pool balanced --register-suffix _B3 --register-suffix "_D#4" --register-suffix _G4 --register-suffix _B4
python -m utvocal joint-profile data/tyc "$folder/pool-G4-both.json" @field --cv-pool both --suffix _G4
python -m utvocal joint-profile data/eval-chiaki/ChiakiCV_tandoku "$folder/pool-cv-syllables-B.json" @field --cv-pool syllables
python experiments/nucleus_support.py @banks @newTime @revised @dec --atlas outputs/joint/atlasA.json --device cpu --out "$dir/nucleus-A.json"
python experiments/nucleus_support.py @banks @newTime @revised @dec --atlas outputs/joint/atlasA.json --device cuda --audio --previous "$dir/nucleus-A.json" --out "$dir/nucleus-PCM.json"
python experiments/nucleus_octave.py @banks @newTime @revised @dec --atlas outputs/joint/atlasA.json --device cuda --previous "$dir/nucleus-PCM.json" --out "$dir/nucleus-high.json"
python experiments/paired_nuclei.py @banks @tuning @dec @updated --archive data/raw/tyc-study/unofficial.zip --atlas outputs/joint/atlasA.json --prior "$dir/original-A.json" --balanced "$folder/pool-all-balanced.json" --pooled "$folder/pool-G4-both.json" --other "$folder/pool-cv-syllables-B.json" --device cpu --out "$dir/pool-A.json"
~~~
