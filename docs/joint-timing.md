# 分开预测辅音时长和韵腹位置

## 从一个长得异常的 /p/ 入手

[单歌手时序](articulation.md)里 /p/ 的两个中位位置相差 235 ms。回查 [NIT 训练集](joint-data.md)，10 个 /p/ 全来自同一首歌，6 个紧随闭塞标签 `cl`。另外 4 个中位时长 95 ms。PJS 有 25 首中 34 个不带前置闭塞的 /p/，中位数 74.09 ms。不能用一首歌里的促音去估计所有普通 /p/。

- [对齐](../experiments/attack_alignment.py)时只比较有序的辅音与韵腹符号，不按时间挑最近的音符。计算最长公共子序列的前后缀长度，保留所有最长匹配都同意的对应。NIT 的训练、验证、测试分别在 1,981、706、757 个音符上逐采样复核原有上下文标签，全部吻合，仍用原始标签。
- PJS 的训练、验证各排除两首 MIDI 和 XML 音列不符的歌。其余依次有 68、13、15 首，得到强制匹配 2,612/2,746、480/500、501/527。未确定的音符仍提供上下文，不提供监督。只合成普通音节，暂未做促音专用时序。
- [拟合](../experiments/fit_joint_timing.py)分别估计辅音宽度以及相对谱面起点的韵腹偏移。排除前置闭塞的观测。每种辅音的中位数按出现歌曲数向同类发音的中位数收缩，歌手之间等权。以逐曲去中心的残差为监督，分别用 Huber 阈值 18 和 35 ms 的加权岭回归，仍输出两个绝对时间。新 /p/ 中位间距 81.55 ms，具体时长继续受乐谱上下文和最短间距约束。
- 仅用 19 首验证曲比较旧模型和三种正则化、四种韵腹位置处理。以两端点平均绝对误差加 0.25 倍辅音时长误差作为选型值，选中 `15/neutral`，即正则系数 15，典型韵腹的中位偏移归零。验证值 41.78 → 34.52 ms。识别具体问题前已经看过旧基准，下表属于回归检查。

## 计时标注与谱面

表内均为平均绝对误差，单位 ms。先曲内平均，再逐人等权。辅音时长只用有辅音的音符，没有这类音符的歌曲或歌手不按零分计入。/p/ 一列按全部 /p/ 实例计。

| 分组 | 方案 | 两端平均 | 起音 | 韵腹 | 辅音时长 | /p/ 时长 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 两位歌手，21 首，1,258 音 | 旧 | 42.26 | 42.01 | 42.51 | 22.25 | 43.40 |
| 同上 | 新 | 33.91 | 34.48 | 33.35 | 19.92 | 21.73 |
| 外部 22 人，109 首，11,936 音 | 旧 | 31.57 | 34.00 | 29.14 | 28.95 | 150.92 |
| 同上 | 新 | 29.50 | 34.64 | 24.35 | 27.32 | 59.28 |

外部采用[蠱毒企画](kodoku.md)本机非商业研究数据。8,643 个有辅音的音符覆盖 21 人，/p/ 只有 59 个。两端都在 ±30 ms 内的从 5,493 增至 6,084 个，±60 ms 内反而从 9,798 降至 9,754。韵腹偏差超过 100 ms 的从 196 增至 208。两位训练歌手的测试改善主要在 PJS，NIT 辅音时长误差 24.61 → 24.88 ms。

以歌手为单位对两方案差值重抽 10,000 次，NumPy default_rng 种子 118，每项独立重置。新减旧的 95% 百分位区间，两端平均 −5.11 至 +1.14 ms，起音 −2.25 至 +3.52，韵腹 −8.23 至 −1.02，时长 −2.47 至 −0.84。每首分别扣除两端的中位偏差后，平均误差 25.75 → 24.25 ms，21/22 人下降。这个扣除只做诊断，不用实唱修正生成时间。

## 合成后的复核

用新时序从 guidedA 第 2,500 步按[相同配方](refinement.md)重新做 1,800 步声学训练，两次运行都选中第 1,500 步，验证值 0.72943。保存为 clockB。GTX 1050 Ti 上这一段训练与定期验证约 130 秒，初始准备另约 19 秒。模型和时序文件按指纹配对加载。

1. 在 NIT 和 PJS 的 21 首测试曲，用全参考、固定随机残差、94,000 步编解码器重新测量。NIT 元音谱差 2.985 → 2.893 dB，命中 642 → 648/703。PJS 为 3.714 → 3.652 dB，301 → 308/351。NIT 应当很轻且无基频证据的 1,444 个窗，合成仍有 994 个满足周期发声条件，原为 998 个。收声问题仍在。
2. 在[495 个独立 CV](initials.md)上，Flow8、mean100、五个独立元音、同一分类器。从旧时序加 auxA 换为新时序加 clockB，降八度、原调、升八度分别从 244、259、193 变成 256、267、189。原调 k、g 只有 6、3 个命中，各 45 个。移调和新声库是单独的困难。
3. 在[21 人整曲测试](held-audio.md)中，先逐曲复核旧设置的音高结果、元音混淆和波形谱差。换时序后重新计算自动音高。中间行只在[诊断脚本](../experiments/held_clock.py)中使用不配套的时序与声学权重。三次均使用五段参考、mean75、Flow8 和能量限制。21 人与上一节时序核验的 22 人分母不同。

| 整曲 101 份 | 元音谱差 dB ↓ | 五选一 /9,192 | 本人参考胜率 | 局部变化误差 dB ↓ | 请求 F0 ±50 音分 /9,574 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧时序与 auxA | 5.046 | 8,031 | 81.48% | 0.518 | 9,478 |
| 新时序与 auxA | 5.036 | 8,015 | 未测 | 0.523 | 9,477 |
| 新时序与 clockB | 5.044 | 8,027 | 81.33% | 0.527 | 9,481 |

正确参考的优势和元音命中没有显示稳定变化，局部变化误差反而增加约 0.009 dB，按歌手重抽的区间为 +0.003 至 +0.016。两个正式设置的元音谱差变化区间为 −0.010 至 +0.006 dB。

| 7,150 个 11 行辅音 | 取窗中心 | 命中 | 各行等权 |
| --- | --- | ---: | ---: |
| 真人 | 实唱韵腹 | 4,658 | 59.64% |
| 真人 | 谱面起点 | 4,224 | 54.14% |
| 旧合成 | 谱面起点 | 3,292 | 47.06% |
| 新合成 | 谱面起点 | 3,695 | 56.49% |
| 旧合成 | 预测韵腹 | 3,416 | 52.32% |
| 新合成 | 预测韵腹 | 3,766 | 57.70% |

固定谱面起点时，逐曲再逐人等权的命中变化为 +5.95 个百分点，按人重抽区间 +4.04 至 +7.68。按各自预测韵腹取窗为 +5.38 个百分点，区间 +3.03 至 +7.66。分类器和合成器共享训练歌手，故只能支持当前量表上的改善，不能当作听感、真人相似度或歌词正确率的结论。

## 5 秒乐句

依照[常驻进程与真实宿主程序集检查](local-worker.md)，加入[个人音高建议](relative-pitch.md)和能量限制。以下计时各 30 次，包含传输并取回完整 PCM，单位毫秒。

| 设备 | 冷启动含预热 | 预览 P95 | 48 kHz 中位 / P95 / 最慢 | 44.1 kHz P95 |
| --- | ---: | ---: | ---: | ---: |
| GTX 1050 Ti | 8,041 | 9.95 | 100 / 110 / 117 | 201 |
| i5-6400 | 5,832 | 9.54 | 378 / 516 / 791 | 688 |

两端均返回 240,000 个 48 kHz 样本，音符内部 322/322 个音高窗命中，边缘仅避开 25 ms 时为 399/410。另用真实 UTvTU 程序集构造有变速和先行发声的乐句，提前量 4,263 样本。两个设备末音均有 55/55 窗在 +100 ±5 音分。整句避开边界 80 ms 时为 370/372，另两窗缺测。未运行图形界面或播放。

## 复现

沿用[声库参数](joint-bank.md)、[起音诊断](initials.md)、[整曲](held-audio.md)、[宿主夹具](local-worker.md)及[个人调教](relative-pitch.md)的路径。其中 `$joint` 与 `$clock` 仍指旧设置。重新生成预推理文件，不能沿用旧的手绘曲线时钟。

~~~powershell
$raw = @("--data","data/joint-A","--nit","data/performance23","--pjs","data/raw/pjs")
$priorTime = @("--timing","outputs/performance/attackV2/timing.json")
python experiments/fit_joint_timing.py @raw @priorTime --out outputs/initial/timing-B
python experiments/fit_joint_timing.py @raw @priorTime --frozen outputs/initial/timing-B --held data/eval-kodoku-v2 --out outputs/initial/timing-test-B.json
$newTime = @("--timing","outputs/initial/timing-B/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
$refit = @("--field","outputs/joint/jpB/harmonic-0.5.json","--parent","outputs/joint/guidedA","--vowels","outputs/singer/dev.json","--device","cuda")
python experiments/refine_score.py @raw @newTime @refit --aux .6 --out outputs/joint/clockB
$compare = @("--runs","outputs/joint/clockB","--checkpoint","outputs/v2/continued/best.pt")
python experiments/audit_refinement.py @raw @newTime @refit @compare --split valid --out outputs/joint/clock-B-valid.json
python experiments/audit_refinement.py @raw @newTime @refit @compare --split test --reserved outputs/singer/reserved.json --valid outputs/joint/clock-B-valid.json --out outputs/joint/clock-B-test.json
$revised = @("--field","outputs/joint/jpB/harmonic-0.5.json","--joint-model","outputs/joint/clockB/best.pt")
python experiments/initial_score.py @banks @probe @newTime @revised @dec --atlas outputs/joint/atlasA.json --device cpu --out "$dir/score-B.json"
python experiments/held_clock.py @clock @joint @dec @probe --intonation outputs/pitch/jointA/pooled.json --held data/eval-kodoku-v2 --prior outputs/joint/held-B.json --device cuda --audio outputs/joint/held-audio-A.json --updated outputs/joint/clockB/best.pt --updated-timing outputs/initial/timing-B/timing.json --out "$dir/clock-A.json"
foreach ($device in "cuda","cpu") {
    python experiments/worker_probe.py @newTime @revised @dec @voices @models @curves @style --device $device --runs 30 --out "$folder/worker-$device-clock.json"
    python experiments/editor_probe.py @newTime @revised @dec @voices @models @style --device $device --host "$hostDir" --out "$folder/host-$device-clock.json"
}
~~~
