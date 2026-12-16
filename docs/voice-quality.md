# 真实发声与表情代理指标

## 日语孤立元音

使用 Parham Mokhtari 和 Daisuke Morikawa 的 [TPUVQ v1](https://isd.pu-toyama.ac.jp/~parham/sp_TPUVQ_v1.html)。引用为 *Introducing a Japanese multi-talker database of laryngeal voice qualities*, Proceedings of the Spring Meeting of the Acoustical Society of Japan, Paper 2-3Q-10, pp. 1165–1166 (2022)。仅在本地研究，严禁再分发原数据。实验只输出汇总统计，不用于拟合、打包或权重发布。

16 人 × 5 个日语元音 × 3 档要求响度 × 9 种要求发声，共 2,160 条。这里分析说话的独立元音。资料中表演者在模仿指令时成功程度不一。[实验](../experiments/tpu_audit.py)同时报告按文件夹指令分组和仅保留双侧听标单元格恰为「〇」的结果。附注、三角和其他标签都不纳入后一组。表格没有作为输入条件传给任何生成模型。

[测量](../experiments/voice_qualities.py)先按原采样的累计能量中点截 320 ms，重采样至 48 kHz，峰值统一到 0.5。分别在中间三个 80 ms 窗中估计 H1−H2、2.3–5 kHz 相对 120–1,200 Hz 亮度、6.8–16 kHz 相对 0–6 kHz 能量、0.8–5.8 kHz 偏离谐波线的功率。H1−H2 取实测基频及其二倍频的 Hann 加窗投影幅度比，未作共振峰校正。稳定窗要求 16 帧周期强度均 ≥0.85、RMS 均 ≥0.004、段内极差 ≤100 音分。至少两窗稳定且各稳定窗的中位 F0 相差 ≤100 音分才报依赖音高的量。

配对固定人、元音和要求响度，比较目标发声减 ModalV 的中位差。左边列出严格听标、稳定对数和稳定对的 F0 差。右边再限 F0 差在 ±50 音分内。所有能量比用 dB，正号表示增加。低于五个匹配对的结果不解读。

| 目标 | 双侧〇 | 双稳定 | F0 差，音分 | 近同音高 | H1−H2 | 亮度 | 高频能量 | 非谐波占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TenseV | 202 | 124 | −3 | 30 | +1.54 | +1.04 | +3.05 | +0.69 |
| BreathyV | 216 | 162 | −201 | 18 | +8.59 | −4.95 | +0.50 | +3.83 |
| WhisperyV | 217 | 129 | +29 | 36 | +9.31 | −0.17 | +4.14 | +7.33 |
| Falsetto | 173 | 140 | +937 | 1 | — | — | — | — |
| HarshV | 46 | 9 | −80 | 3 | — | — | — | — |
| CreakyV | 145 | 49 | −399 | 2 | — | — | — | — |
| Creak | 149 | 12 | −325 | 1 | — | — | — | — |
| Whisper | 226 | 0 | — | 0 | — | — | — | — |

**紧张度的固定 H1−H2 规则未通过自然录音核对。** 在 30 对 TenseV 里有 20 对升高，10 个人中 6 人的中位变化为正。若把[当前紧张度](v2-expression.md)正端设定的 −5 dB 直接用作变化量预测，每人先求 MAE 再平均，从原样的 2.53 dB 增至 6.25 dB，无一人改善。未筛听标的 37 对变化中位数也为 +2.22 dB。该测量不等于验证了反向一定有效。说话提示、唱歌的挤压质感和声带生理状态不等价。原旋钮仍可控，避免给旧渲染偷偷反转方向，后续需要同人同调的受控歌声数据。

气声相关两组的非谐波占比、谐波平衡均变化。仅叠加整形噪声只能验证部分声学响应。假声在稳定对中 H1−H2 中位变化 +8.87 dB，但几乎没有基频匹配对。若直接从这批样例学习假声分类器，很容易把抬高近八度当成假声。无调、粗糙、低频不规则的声音也不能只取稳定窗后推断整体。

## 复算

官网下载的原包校验 SHA-256 为 `19f6ddeb69bcf4bb12260e671f939ebb77d0c15ee1df639f276385de258a2cc0`。脚本只读 ZIP 内的单元音和随包标注，不保存波形、逐条包络或可重用的声库参数。

~~~powershell
python experiments/tpu_audit.py --archive data/eval-tpu/TPUVQ_v1.zip --out outputs/check/tpu.json
~~~

## 粗糙音色的极端参照

另用 Modan Tailleur、Julien Pinquier、Laurent Millot、Corsin Vogel、Mathieu Lagrange、Axel Marmoret、Bastien Pasdeloup 发布的 [Extreme Metal Vocals Dataset v1.1](https://zenodo.org/records/17813678)，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。引用 Tailleur 等，*EMVD dataset: a dataset of extreme vocal distortion techniques used in heavy metal*，[CBMI 2024, 126–130](https://doi.org/10.1109/CBMI62980.2024.10859205)。原始音频和元数据留在本地。极端金属嗓 DeathGrowl 只用来观察强烈粗糙纹理，未把它等同于用户希望实现的有明确旋律的怒音。

[源数据处理](../experiments/extreme_paired.py)只取 authors_rank 为 1 或 2 的 a、i、u 持续发音，按同一歌手、同一要求音域 Low 或 Mid、同一元音配对 ClearVoice 与 DeathGrowl。遇多条时先用高等级，平局按文件名选。排除歌词。原配套 split0 中同一歌手可以跨分区，这里对歌手整数编号取模 5，余 0、1 分别留给测试和验证。原始 48 kHz 录音取累计能量中点附近 320 ms，单声道，峰值统一为 0.5。用 PCM 哈希检查 228 个源文件没有重复。

| 分组 | 歌手 | 成对元音 | 清声稳定 | DeathGrowl 稳定 |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 12 | 72 | 70 | 1 |
| 验证 | 3 | 18 | 18 | 0 |
| 测试，先封存 | 4 | 24 | — | — |

72 个训练对的周期置信度中位差 −0.439，频谱平坦度升高 11.73 dB，6.8–16 kHz 相对能量升高 9.84 dB，亮度差仅 +0.44 dB。上述变化都包含无可靠音高的录音。要求相同音域无法保证唱出同一音高。单纯提高亮度没有覆盖这些改变，直接逼近极端纹理可能丢失目标音高。

下载上述版本的 `metadata_files.csv`、`audio.tar.xz` 到同一目录。读取器验证原包 SHA-256，流式读取配对表所需的 WAV，不按 TAR 内路径解包。

~~~powershell
python experiments/extreme_paired.py --data data/emvd --out data/emvd-320
~~~

## 保留旋律的纹理实验

[训练与复核](../experiments/texture_transfer.py)对清声和粗糙成对元音学习 48 带的对数功率形状关系。每带只含偏置及一个限于 0 到 1 的斜率。斜率带相邻频带平滑，向共享值收缩。不使用歌手编号、音高、元音标签或同一歌手的目标样本进行推理。[推理模块](../utvocal/texture.py)在 5 ms 帧上按 65 ms 短时统计调制白噪声，跟随输入能量。保护低频时，650 Hz 以下随机振幅乘 0.32，至 1,650 Hz 线性恢复为 1，省下的功率分配回清声。

验证用独立的 80 ms 窗，比较 80 Hz 起 23 个三分之一倍频程上去均值的对数能量。目标模板是同一人同域三个真实极端元音，清声模板另算。身份用同元音同音域的其他歌手作干扰。50 ms 时域音高计只以清声可测窗为分母，输出未检出计失败。三个固定随机种子重复的窗并非独立样本。

在三名验证歌手上对照五种谱形及三种随机激励，保留 local_shelf，强度 0.55。此时清声到真实极端参照的谱形 MAE 从 9.061 降至 5.982 dB。清声模板 54/54 个元音命中，真实极端模板 52/54。按清声实测音高 ±50 音分命中 1,265/1,272，无八度错。去掉低频保护后相同强度只剩 24.8% 的音高命中。再提高到 0.85 虽然 MAE 较低，清声模板命中降为 50/54。候选本地 SHA-256 为 `de801548b6e2dcf93b04b5bc8f206c9a7e82ac61649d93fee3668ba7ecf77847`。冻结后对照原形状、清声加固定谱差、群体形状、局部斜率及去掉低频保护。只比较数值。

~~~powershell
python experiments/texture_transfer.py --data data/emvd-320 --out outputs/rough/dev
$root = "outputs/rough/dev"
$files = "source_shelf","offset_shelf","population_shelf","local_white","local_shelf" | ForEach-Object { "$root/$_.json" }
python experiments/texture_transfer.py --data data/emvd-320 --out outputs/rough/test --frozen $files
~~~
