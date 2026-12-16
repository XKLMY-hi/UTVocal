# 和原版 UTAU 同音对照

这组实验直接使用飴屋／菖蒲发布的 [UTAU](https://utau2008.xrea.jp/) 在本机安装的 `resampler.exe`，另有[UTvTU 的 Worldline 对照](worldline.md)。两者独立测量，不能互相代替。评测条件选择了合成任务共同具备的数值指标。仍缺相同歌词和角色演绎下的盲听，不能据此宣称音质和演唱表现超过原版。

## 原版引擎和隔离

- 以引擎本身报告的 Voice resampler tool Ver14.02r 为准。可执行文件 SHA-256 为 `fca8affa0398f157bd2a00e3d07e400c60c1c03c190e9bcb5e89e17dad7abd4c`。安装目录的说明写 0.4.19，图形程序文件属性写 0.04.0018，未用图形程序版本推定渲染器版本。
- [复核脚本](../experiments/original_reference.py)使用独立的临时目录和 ASCII 文件名。逐个复制经过核对的 WAV，每份录音独用一份由原版引擎计算的 frq。只用参数数组直接启动本机已安装的程序，不执行 UST 的工具路径或任何命令文本。宿主、源库和用户缓存不写入。临时的 WAV 和 frq 在实验后移除，不进入训练或分发包。
- 参考引擎的内置命令行帮助、[OpenUtau 的调用约定](https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/ExeResampler.cs)和 [CrazY 的参数说明](https://note.com/crazy_utau/n/n59f4285f9b81)确定传参顺序。对程序产生的 240 Hz 谐波信号，原版请求 A3、A4、C♯5 时测得主峰 220、440、554 Hz。请求 400.000、402.310、520.431 ms 时各多出约 1 ms。按与 Worldline 相同的转换滤波器重采样到 48 kHz，尾端仅允许去掉不超过 2 ms 的多余部分。没有填补丢失的韵腹。

## 固定单音面板

使用 [つくよみちゃんUTAU音源（CV.夢前黎）](https://tyc.rei-yumesaki.net/material/utau/) 八层，沿用[元音实验](numeric-validation.md)和独立的 /t h r/、/g z b p/ 两组。各层五个孤立元音作模板，三组 CV 分别 160、120、160 个，文件互不重叠。复测三组模板时不把它们算成更多独立样本。

1. 原版固定子音速度和音量 100、调制 0、无额外参数、平音。按 OTO 的起止采样点请求等长输出，保留固定段。每条音分 −1,200、0、+1,200 三种目标。原版分析原始整份 WAV，神经模型编码实际使用区间。这里比较两条可用路径。
2. 使用同一计分器。从先行发声点起，每 10 ms 对完整的 50 ms 音频窗估计一次音高，±50 音分命中，未检出也计失败。五选一元音检索只取韵腹中央一半，用 200 至 4,000 Hz 的相对能量。分别固定孤立元音原录音作模板，或用各引擎自己在相应移调下的孤立元音作模板。
3. 比较时重新核对文件指纹、起止点、先行发声、标签、原始检索结果和音高分母。报告三档原模板和自身模板上的命中、配对改善与退步、音准和八度错。没有 wavtool 和拼接参与单音打分。重复音阶和移调不等于独立的歌手。

~~~powershell
$engine = "D:/UTAU/resampler.exe" # 本机安装的原版
$model = "outputs/v2/continued"
foreach ($panel in "ksnm","thr","gzbp") {
    python experiments/original_reference.py --engine $engine --panel $panel --out "outputs/v2/original-$panel.json"
    python experiments/compare_vowels_v2.py --panel $panel --checkpoint "$model/best.pt" --device cuda --out "$model/$panel.json"
    python experiments/original_reference.py --previous "outputs/v2/original-$panel.json" --vowels "$model/$panel.json" --out "$model/original-$panel.json"
}
~~~

## 四路单音结果

[第 94,000 步](pretrain-results.md)使用默认音高网格。[汇总器](../experiments/engine_summary.py)要求四路使用相同 440 条 CV、40 条独立元音、相同宿主与神经权重。不合成时，以原录音模板查询原 CV 命中 415/440。斜线依次为降八度、原调、升八度。最后一列要求同一条 CV 在三档均命中。

| 引擎 | ±50 音分 /11,905 窗 | 八度错 | 原录音模板 /440 | 各自同音高模板 /440 | 三档均对，原录音 / 自身 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTAU 原版 | 10,233 / 11,890 / 11,829 | 93 / 0 / 62 | 303 / 405 / 285 | 415 / 419 / 388 | 265 / 374 |
| UTvTU Worldline | 11,879 / 11,871 / 11,693 | 0 / 0 / 15 | 418 / 417 / 316 | 415 / 412 / 374 | 313 / 361 |
| UTVocal V1 | 9,558 / 11,563 / 11,899 | 0 / 0 / 0 | 186 / 170 / 93 | 327 / 307 / 252 | 29 / 195 |
| UTVocal V2.1 | 11,898 / 11,900 / 11,896 | 0 / 0 / 4 | 405 / 408 / 341 | 412 / 411 / 371 | 330 / 359 |

- 从 UTAU 换到 V2.1，固定原录音的降、原、升三档分别修回 117、17、71 条，另损失 15、14、15 条。相对 Worldline，修回 6、6、35 条，另损失 19、15、10 条。只看后两组辅音的 280 条，升八度原录音模板的 UTAU、Worldline、V2.1 分别有 182、202、210 条命中，自身模板分别有 246、237、233 条。
- 原录音模板测跨音高保持，自身模板对系统性的谱形改变比较宽容。V2.1 升八度与原始模板的距离中位数为 6.21 dB，UTAU 为 7.10 dB。但使用同音高模板时，V2.1 三档都低于 UTAU。V2.1 升八度时 99 个原模板错误中有 59 个 /i/ 和 28 个 /u/。元音高音区可分性仍是瓶颈。
- 降八度原版 11,905 个窗中有 1,578 个未检出。参考音高由目标指令给出，测量失败可能和气声、噪声、谐波分布有关。不能把所有未检出解读成演唱时唱错了音。

先按[Worldline 说明](worldline.md)构建只读宿主探针。下面以相同三组输入复测并核对。

~~~powershell
$groups = @("ksnm","thr","gzbp")
foreach ($panel in $groups) {
    python experiments/worldline_reference.py --host "$hostDir" --vowels "$model/$panel.json" --out "$model/host-$panel.json"
}
$candidates = $groups | ForEach-Object { "$model/$_.json" }
$originals = $groups | ForEach-Object { "outputs/v2/original-$_.json" }
$hosts = $groups | ForEach-Object { "$model/host-$_.json" }
python experiments/engine_summary.py --candidate @candidates --original @originals --worldline @hosts --out "$model/engines.json"
~~~

## 原版 resampler 和 wavtool 的五秒合成

[乐句对照](../experiments/original_phrase.py)锁定[八音符日语 UST](../examples/sora.ust)以及 [Chiaki 单音库和つくよみちゃん连续音库](v2-corpus.md)。在同一时间轴上比较三路 48 kHz 波形。原版两程序均为安装目录原文件，其中 `wavtool.exe` 的 SHA-256 为 `3717891b7cbc788731bbf7459d724283923b4642ba687ca269ee81bd18370cb0`。

1. 原版重采样并由 wavtool 按给定交叠、包络和偏移拼接。仅在临时目录读取原版产生的头和数据，随后转到 48 kHz。
2. 重用同一批原版单音，以神经路径的等功率淡变和 48 kHz 混合代替 wavtool，用于区分单音与拼接的影响。
3. 神经渲染器用同一批别名和 OTO，启用高次谐波跟随，不加额外表情。

此处是两个原版程序加统一的实验调度，未复现图形编辑器的默认连音和调教策略。原版保持速度 100，当连续音先行发声长于乐谱允许的提前量时，采用 STP 跳过多余的开头。神经路径会压缩这一段。短音的辅音保留方式不同。两路共享音符位置和音高曲线，音高预推理由[谱面模型](tuning-pilot.md)独立完成。UTAU 端选择 125 BPM 的五 tick 网格，每 5 ms 一个时刻，把相对音高取整为音分，按有符号 12 位编码。这是引擎内部曲线步长，原谱面速度和时值不变。声库没有作为模型训练输入。

- 平音、自动调教、末音编辑三种输入。编辑在最后一个音节追加约 100 音分抬高和 5 Hz、峰值 55 音分颤动，首尾各 100 ms 渐变。原有曲线保留，编辑前后分别合成。
- 50 ms 计量窗必须完全在音符起拍后及单元结束前。±50 音分命中的分母含未检出。误差只在三者均检出的同一批窗口计算。第四项测编辑响应，以编辑前后目标差值绝对值至少 35 音分的窗口为准，直接比较实测音高变化和指令变化。没有按测得延迟后移目标。
- 校准时使用 240 Hz 输入，A3 上叠加 +100 音分和正、负两种相位的 3 Hz、140 音分正弦，每种各 96 个读数，全部检出，MAE 各为 3.28、3.60 音分。wavtool 拼接三段各 500 ms、两处各重叠 40 ms 的信号，结果 1,420 ms。
- 八音符实测两个声库都只有末尾静音少了两个 44.1 kHz 采样点。仅在尾部静音对齐总长度，没有平移音符。原版首轮生成 frq、后两轮复用。调用还含临时文件、进程启动，且后台有其他运算，不据此比较引擎速度。

~~~powershell
$orig = @("--engine","D:/UTAU/resampler.exe","--wavtool","D:/UTAU/wavtool.exe")
$banks = @("--cv","data/eval-chiaki/ChiakiCV_tandoku","--tyc","data/tyc")
python experiments/original_phrase.py @orig @banks --score examples/sora.ust --tuner outputs/pitch/nit2/tuner.json --checkpoint "$model/best.pt" --out "$model/original-song.json"
~~~

## 同谱合成结果

三条路径在每个条件的所有测量位置均检出。下表给出实测与指令的平均绝对误差，单位为音分。最后一列是三条路径各自命中 ±50 音分的窗数。

| 声库和指令 | 窗数 | 原版 | 原版单音共用混合器 | V2.1 | 命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CV 平音 | 372 | 3.699 | 3.698 | 0.300 | 372 / 372 / 372 |
| CV 自动 | 372 | 3.773 | 3.773 | 0.655 | 372 / 372 / 372 |
| CV 编辑 | 372 | 3.823 | 3.826 | 1.444 | 372 / 372 / 372 |
| CV 编辑响应 | 92 | 3.486 | 3.509 | 3.000 | 92 / 92 / 92 |
| VCV 平音 | 314 | 1.356 | 1.373 | 2.023 | 314 / 314 / 314 |
| VCV 自动 | 314 | 2.112 | 1.923 | 1.791 | 311 / 312 / 314 |
| VCV 编辑 | 314 | 3.431 | 3.247 | 2.702 | 311 / 312 / 314 |
| VCV 编辑响应 | 92 | 4.685 | 4.705 | 4.247 | 92 / 92 / 92 |

VCV 平音原版误差更低。即使 VCV 编辑响应的平均误差降低，P95 仍从原版 12.13 变为 12.67 音分。CV 实验的原版和共用混合器结果很接近，主要差异发生在单音生成。单条乐句只检查传入的曲线是否兑现，不能用来证明自动调教比真人自然或歌声质量优于另一种引擎。
