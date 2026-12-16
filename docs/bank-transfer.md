# 只用孤立元音，补全未录的 CV

这个原型把[纯谱面生成](score-acoustic.md)和声库测量连接起来。先从同一个音阶或子库取 1 到 5 个日语孤立元音，保存校正量和来源指纹。随后可以关闭声库，按谱面生成。它校正韵腹音色，辅音、时序、自动音高和力度变化仍来自共享先验。原有的按别名取样路径保持独立。有采样时不自动切换，也没有把声库录音放进训练集。

## 预处理与编辑

[读入器](../utvocal/bank_timbre.py)首先找 VCV 的 `- あ` 一类别名，再找 CV 的 `あ`。只在指定后缀或音阶查找，音阶沿用 prefix.map 的回退规则。80 ms 窗中心需晚于先行发声点至少 60 ms，要求整窗周期强度 ≥0.85、音高极差 ≤100 音分、RMS ≥0.004 且与本段峰值 RMS 相差不超过 20 dB。按频谱稳定性、音高变化和周期强度选择一窗。共享同一录音只取一次。无法可靠估计音高的材质继续使用原有材质路径。

[校正器](../utvocal/vowel_profile.py)用每个实测元音的四舍五入 MIDI 音高生成一个 400 ms 孤立元音作为参照，取拍点后 120 至 200 ms 的平均包络。测量与参照均在 125 至 6,400 Hz 的 32 个固定频点上减去自身均值。搜索单一频率伸缩 s 和谱对比度 g，让所有参考的绝对偏差尽量小。伸缩候选为 2 的 −0.48 到 0.96 次幂，指数步长 0.01。超范围时保持端点。每个候选的 g 来自带回归到 1 的最小二乘，正则项 0.005，限于 0.5 到 2.5。选择时加入 0.025 × |log₂ s| 的代价。s 只描述两套测量的频率轴差异，不能解释为生理声道长度。

已匹配的包络残差平均后乘 0.6，得到全局偏移。已有元音用 80% 本元音残差和 20% 全局偏移。缺元音仅用全局偏移。沿时间用 7 帧三角窗平滑修正量。音量、频带、音高、周期性和时长保留原值。对照组固定 s 和 g 为 1，使用相同的残差处理。

以下示例在仓库根目录运行，权重见[谱面先验](score-acoustic.md)。个人资料仅保存在本机，含来源录音指纹与可复用音色参数。它没有加密，勿随软件分发。输出文件需在声库外且尚未存在。

~~~powershell
$models = @("--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
$acoustic = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt")
$codec = "outputs/v2/pilot23_200x64/best.pt"
python -m utvocal profile voicebanks/MyBank outputs/local-profile.json @models @acoustic --vowels aiue
python -m utvocal score-plan examples/sora.ust outputs/song-pitch.json @models
python -m utvocal score-render examples/sora.ust outputs/song-metrics.json @models @acoustic --checkpoint $codec --pitch outputs/song-pitch.json --profile outputs/local-profile.json --expressions examples/sora.expression.json
~~~

- 多音阶库加 `--note G4` 或精确的 `--suffix _G4`。零散 WAV 先[生成索引](loose.md)，再加 `--sample-index 文件名`。
- `--vowels aiue` 故意不取 /o/。省略则尝试全部五个元音。输入文件不足时报告跳过的元音。当前数值验证覆盖四个及五个参考。
- 编辑 `cents_from_A4` 数组时，以 A4 为零、每半音 100 音分、每 5 ms 一个值。首帧中心相对谱面为 120 减去 lead 个采样点。传入曲线时直接使用该值，跳过自动音高预测。乐谱和模型摘要不匹配时拒绝使用。
- 结果为 JSON 时只输出数值。将目标扩展名改成 `.wav` 才会生成 48 kHz 浮点音频，可加 `--peak-dbfs -1`。省略 `--profile` 只使用乐谱先验。此次实验没有发布音频。

## 开发集

[诊断代码](../experiments/bank_transfer.py)使用[本地评测素材](v2-corpus.md)中的[つくよみちゃんUTAU音源（CV.夢前黎）](https://tyc.rei-yumesaki.net/material/utau/)八层和 [Vocal: Chiaki（千亞紀 CHiAKi）](https://chiaki.ch/character/chiaki) 单音库一层。各层独立取 5 个孤立元音参考、20 个未给模型的 /k s n m/ 行查询。测量 225 条录音，查询共 180 次。四参考组对每次请求都完全移除同元音的孤立录音。合成器只获得参考资料和乐谱，真实 CV 仅作事后判分。

每个音符时长 400 ms，前后留休止，按所在层的标称音高请求，手改音高不重新适配频谱。与匹配音阶、相同辅音行的五条真实 CV 录音做包络平均绝对距离比较。分数计最近一条是否对应请求元音，平局、无声、弱周期算失败。另比较同为 G4 的三个子库，以同一 CV 猜来源风格。仅测韵腹，不衡量辅音是否清楚。重复音阶和不同唱法不能当成独立歌手。

| 输入 | 生成前控制帧 MAE dB | 生成后 MAE dB | 降八度 / 原调 / 升八度命中，各 180 | 原调风格命中 /60 |
| --- | ---: | ---: | ---: | ---: |
| 无个人参考 | 10.32 | 10.09 | 41 / 43 / 34 | 20 |
| 4 个，偏移 | 9.18 | 8.99 | 36 / 37 / 24 | 23 |
| 4 个，频率伸缩与偏移 | 5.15 | 5.44 | 150 / 149 / 116 | 22 |
| 5 个，偏移 | 4.58 | 4.82 | 159 / 158 / 124 | 29 |
| 5 个，频率伸缩与偏移 | 4.50 | 4.75 | 169 / 166 / 134 | 30 |

每个条件的 1,440 个时域 F0 窗全数命中 ±50 音分。升八度丢失元音命中时，目标旋律没有一同偏移。改变来源则相反。固定目标谱面，单独换四个普通音阶的参考，四参考的控制帧包络波动从偏移法的 1.83 dB 增加到 2.57 dB，五参考从 3.65 增至 4.04 dB。频率伸缩提高了部分元音的准确度，但未消除对来源的依赖，风格命中依然低。两位音源的结果不足以证明普适性。

锁定上述五个条件及三个移调值，用 /t h r/ 和 /g z b p/ 两组文件独立的 CV 查询做下一步复核。各组共用孤立元音，不能视为未见声库。

## 留出 CV 复核

按提交 `f41eb55` 复核，两组分别有 135、180 条独立 CV。三组加在一起有 495 条查询和 45 条固定参考。所有查询文件指纹互异，且与参考不重合。315 条留出查询都能测到稳定的韵腹窗口。以下是两组按查询等权合计的波形重测。所有条件都使用同一批独立 F0 窗，每个条件 2,520/2,520 命中 ±50 音分。

| 方法 | 原调 MAE dB | 降八度 / 原调 / 升八度，各 315 | 原调风格 /105 |
| --- | ---: | ---: | ---: |
| 无个人参考 | 9.64 | 79 / 80 / 61 | 35 |
| 4 个，偏移 | 8.52 | 61 / 64 / 42 | 37 |
| 4 个，频率伸缩与偏移 | 5.16 | 264 / 260 / 197 | 42 |
| 5 个，偏移 | 4.65 | 284 / 282 / 213 | 46 |
| 5 个，频率伸缩与偏移 | 4.71 | 286 / 283 / 235 | 45 |

缺元音时，原调两组分别由 24 升至 110、40 升至 150。频率伸缩后的 260 个命中里，231 个来自八层 VCV 的 280 条录音，另 29 个来自 CV 的 35 条录音。升八度后，/i/ 误判从 29 增至 57，/u/ 从 13 增至 39，两者合计解释 63 个净损失中的 54 个。五个参考全在时，原调命中仅相差 1 个，频率伸缩的平均误差反而增加 0.06 dB。该选择对缺元音更有价值。现有结果没有证明对未见歌手的身份泛化或缺失唱法生成。

~~~powershell
# 接上文的 $models、$acoustic 和 $codec，路径为本地两份声库
foreach ($panel in "ksnm","thr","gzbp") {
    python experiments/bank_transfer.py --tyc data/tyc --cv data/eval-chiaki/ChiakiCV_tandoku --panel $panel @models @acoustic --checkpoint $codec --render population additive4 warp4 additive5 warp5 --shifts -1200 0 1200 --out "outputs/performance/transfer-$panel.json"
}
~~~

## 把真人歌声上学到的系数用于角色声库

`profile` 增加可选的 `--method scalar --singer-prior outputs/singer/chosen/singer.pt`，对实测和先验之间的偏移使用[学习的系数表](singer-prior.md)。保存后无需再传这份模型。原有两种方法分别为 `--method warp`（默认）和 `--method additive`。同样是四个 80 ms 的参考，下面的试验轮流让目标元音缺失，[同谱实唱](parallel-songs.md)则固定缺 /o/。两项试验的材料和评分参照不同。

| 校准 | 开发 180 原调命中 | 复核 315 降八度 / 原调 / 升八度 | 原调 MAE dB | 原调风格 /105 | 换来源波动 dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四参考，缩减 | 37 | 64 / 66 / 40 | 8.53 | 39 | 1.67 |
| 四参考，伸缩 | 149 | 264 / 260 / 197 | 5.16 | 42 | 2.57 |
| 五参考，缩减 | 105 | 210 / 206 / 149 | 5.79 | 37 | 2.18 |
| 五参考，伸缩 | 166 | 286 / 283 / 235 | 4.71 | 45 | 4.04 |

后四列均为复核。所有移调条件共 47,520 个音高窗，均命中 ±50 音分。缩减法降低了来源音阶的影响，也大幅削弱了这种声库所需的谱形变化，四个参考下几乎退到五选一的机会水平。只追求更小的跨音阶方差会掩盖音色塌缩。维持原默认，不能用这张系数表统一替代频率伸缩。

~~~powershell
foreach ($panel in "ksnm","thr","gzbp") {
    python experiments/bank_transfer.py --tyc data/tyc --cv data/eval-chiaki/ChiakiCV_tandoku --panel $panel @models @acoustic --checkpoint $codec --render warp4 warp5 scalar4 scalar5 --singer-prior outputs/singer/chosen/singer.pt --shifts -1200 0 1200 --out "outputs/performance/scalar-$panel.json"
}
~~~

## 仅凭参考选择校准方式

`profile` 另有 `--method adaptive --singer-prior outputs/singer/chosen/singer.pt`。在已有的三个或更多元音中轮流藏起一个，用其余元音分别拟合伸缩和缩减，预测被藏起的谱形。以两法 MAE 的配对差做决定。只有伸缩平均节省的误差超过配对差样本标准差除以参考数平方根时才选择伸缩。各折有重叠，此项仅作防止过拟合的复杂度惩罚。少于三个参考则用缩减。最后用所有提供的元音重新估计所选方法的参数并保存，仍然不保存训练数据、不读取查询录音。

[复核程序](../experiments/adaptive_profile.py)先用前文的九层声库和[同谱歌声](parallel-songs.md)描述已经看过的材料。另固定交叉试验，采用 wik_wav 以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供的 [LEM 原始语料](https://huggingface.co/datasets/wik-wav/lem-singing-corpus/tree/b0abb62885d662d718af017afff75cea94f4fff8)。沿用[编解码探针](../experiments/lem_probe.py)核验过的日语自然录音，先前未用于选择这套校准方法。只比较同一表演者的三种发声设置，不能视作三位歌手。

- 每种设置七个音阶、五个元音、参考和查询两组，共 210 个不同录音。每份参考按录制顺序取第一个有稳定 80 ms 的标注中心片段。只计能构成完整五元音参考的来源音阶，同时报告覆盖。四参考时把当前请求的元音完全移出，包括校准方式选择。
- 查询用另一个文件六次发音的韵腹中心 80 ms 的平均谱形。仅为判分提取。固定谱面韵腹，音高为目标的标称音高，渲染 240 ms，取中间 80 ms。分别评估同音阶、异音阶和至少相差八度的参考。三选一发声设置和五选一元音均按距离判断，弱周期或平手计错。
- 比较无参考、固定伸缩、固定缩减和参考内选择。音色变化与目标音高是否跟随分开统计。固定发声设置、目标音阶和元音，只改变来源音阶，统计 32 点中心化包络的标准差平均值。所有结果是重复条件的描述统计。

~~~powershell
$prior = @("--singer-prior","outputs/singer/chosen/singer.pt")
python experiments/adaptive_profile.py @models @acoustic @prior --tyc data/tyc --cv data/eval-chiaki/ChiakiCV_tandoku --data outputs/jsut-local/pairs --scores data/performance23 --out outputs/performance/adaptive-retro.json
# 读取官方原始 Parquet 需要额外安装 PyArrow
python experiments/adaptive_profile.py @models @acoustic @prior --lem data/raw/lem/train.parquet --checkpoint $codec --out outputs/performance/adaptive-lem.json
~~~

## 参考内选择与音阶交叉结果

提交 `c1b096a`。九层 UTAU 各有六个校准任务，54 次中有 50 次选伸缩。つくよみちゃん八层的 48 个任务全部选伸缩。Chiaki 单音库在缺 /a/、/e/、/o/ 及五元音齐全时选缩减。16 组实唱四参考中，NIT、JSUT 分别有 4、3 组选择伸缩。四首留出歌的 JSUT 控制帧误差 4.373 dB，元音 98.0%，介于固定两法之间。配对胜率 96.0%，对比幅度 2.982 dB。这里只重新测了控制帧。

LEM 全部 105 份参考均可从第一个标注中心找到稳定窗口。105 份查询在 7 个来源音阶上重复，共 735 个条件。四参考的 105 组中 62 组选伸缩，五参考的 21 组中 13 组选伸缩。表中前三列为 735 个条件的波形重测。最后两列分别表示来源改变时输出的波动，以及来源与目标至少相隔八度时的元音命中。每一方案的 5,880 个独立时间位置读数都落在目标音高 ±50 音分内。同一录音下的重复读数不能视作独立样本。

| 方案 | 谱形 MAE dB | 五选一元音 /735 | 三选一设置 /735 | 换来源波动 dB | 跨八度元音 /240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无参考 | 6.550 | 518 | 245 | 0 | 164 |
| 四参考，伸缩 | 5.137 | 461 | 345 | 1.631 | 150 |
| 四参考，缩减 | 5.443 | 563 | 281 | 1.277 | 186 |
| 四参考，自动 | 5.323 | 480 | 342 | 1.798 | 161 |
| 五参考，伸缩 | 4.335 | 646 | 538 | 2.683 | 203 |
| 五参考，缩减 | 4.674 | 638 | 410 | 1.679 | 199 |
| 五参考，自动 | 4.480 | 623 | 498 | 2.578 | 196 |

以下两处差异关系到解耦。第一，同为五元音伸缩，来源和目标音阶相同的 105 个条件中，元音和发声设置分别命中 104、96。换成其他来源音阶后是 542/630 和 442/630。音准几乎不受影响，识别发声设置却明显变难。第二，四元音自动选择可能随来源切换方法，换来源波动反而比两种固定方法都高。自动模式仅作对照，默认仍用固定伸缩。四参考时元音与音色保持存在取舍。没有用这张表反向调整选择门槛。
