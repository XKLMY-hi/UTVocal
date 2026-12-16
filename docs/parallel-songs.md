# 同一批日语乐谱，换一位演唱者

## 资料与边界

使用 Shinnosuke Takamichi、Naoko Tanji、Hiroshi Saruwatari 发布的 [JSUT-song](https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song)，按官网要求引用此页。只用于本地非商业研究评测。录音及派生目标不再分发，不加入训练、发行权重或独立算力包。商业使用需要另行联系作者。原谱来自[名古屋工业大学 NIT SONG070 F001](pretrain.md) 的 HTS 2.3 演示子集。

[准备程序](../experiments/jsut_pairs.py)核对两份官方 ZIP 的 SHA-256，只在内存读取指定成员。JSUT-song 有 27 份单声道 48 kHz 录音和 26 份带演唱时长的 HTS 标注。045 缺时长标注，录音 50.89 秒，原谱对应录音 148.80 秒，故排除。NIT 的 022、025、048 和 050 没有对应 JSUT-song 录音。其余 26 对共 5,114 个音素，音素顺序和每行 MIDI 全部一致，时长差均在 5 ms 内。只从 NIT 取谱面起止，从 JSUT-song 取独立实唱起止。未用实唱边界调整输入时间或做全曲平移。

按原谱曾在 NIT 的用途分为 17、5、4 首。新演唱者的全部录音均未参与网络训练、音高或时序选型。后文另用其中五首比较音色校准方法。只将 020、023、030、063 四首称为**演唱者和谱面同时留出**。此称呼限于音高、时序和乐谱到声学量的预测网络。编解码器预训练读过全部 31 首 NIT 波形，两位演唱者的录音条件也不同。

## 音高和时序

[冻结复核](../experiments/parallel_performance.py)直接重用[谱面音高模型](tuning-pilot.md)和[首个辅音起点与韵腹起点预测器](articulation.md)。所有方法用相同的音高计、谱面和时钟。没有利用目标声音校正全曲音调、速度或延迟。音高两种检测器读数差不超过 35 音分的谱内窗纳入评测，未按与模型预测的距离筛选。先算每首歌的 MAE 后等权平均，窗口命中直接累加。

| 对应原谱 | 首数 | 有效 / 谱内窗 | 规则 MAE | 神经 MAE | 规则 ±50 | 神经 ±50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 17 | 69,799 / 85,320 | 64.49 | 57.33 | 43,848 | 46,391 |
| 验证 | 5 | 18,268 / 21,900 | 50.04 | 45.54 | 12,819 | 13,340 |
| 测试 | 4 | 15,167 / 18,120 | 78.53 | 70.17 | 9,694 | 10,273 |
| 全部 | 26 | 103,234 / 125,340 | 63.87 | 57.04 | 66,361 | 70,004 |

全部 26 首音高误差方向一致，但 010 的差只有 0.04 音分。所有歌的音符边界区从 95.81 降至 78.44 音分，内部从 49.81 降至 48.05。误差大于 200 音分的窗口数从 5,752 降至 4,368。四首测试曲的边界从 111.42 降至 89.10 音分。结果说明同谱、另一位演唱者也存在可预测的过渡规律，不能说明找到了这个人的个性化颤音或歌声更好听。

| 对应原谱 | 音符 | 元音对拍 ms | 声母中位数 ms | 上下文 ms | 上下文两个点都在 ±60 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 1,774 | 59.33 | 56.15 | 55.64 | 992 |
| 验证 | 467 | 75.51 | 70.94 | 71.35 | 268 |
| 测试 | 344 | 75.65 | 81.02 | 81.92 | 131 |
| 全部 | 2,585 | 64.95 | 62.82 | 62.70 | 1,391 |

上下文时序只比声母中位数少 0.12 ms，测试四首误差高于简单的元音对拍。两位真人的标注点平均相差 57.95 ms。即使事后分别去掉每曲起音和韵腹两组差值的中位数，二者仍相差 50.22 ms。此诊断未进入预测。录音条件、标注差异以及表演习惯的贡献仍然混在一起。不宜根据这一结果自动改写声库的 OTO。

## 复现

按[官网条款](https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song)取得[原始录音](https://ss-takashi.sakura.ne.jp/corpus/jsut-song_ver1.zip)及[时长标注](https://ss-takashi.sakura.ne.jp/corpus/jsut-song_label.zip)，保存在 data/eval-jsut。时长标注使用同一发布者放置录音的 HTTPS 站点。按上面的两项研究准备 NIT 目标、时序及音高权重。中间文件只留在 outputs 里。

~~~powershell
python experiments/jsut_pairs.py --root data/eval-jsut --scores data/performance23 --out outputs/jsut-local/pairs
$study = @("--data","outputs/jsut-local/pairs","--scores","data/performance23","--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
python experiments/parallel_performance.py @study --out outputs/jsut-local/parallel.json
~~~

## 固定乐谱，只换四段参考

[校准对照](../experiments/parallel_identity.py)使用前 17 首取参考，5 首选校准法，最后 4 首复核。两位演唱者在同一音符的第一个元音内分别找稳定的 80 ms。只比较两边实测中位基频差不超过 50 音分的音符。前 17 首有 a/i/u/e/o 各 315/172/176/89/260 个候选。先均匀抽歌，再抽音符，每组五首不同的歌，种子 6089，16 组。每组只取 /a/、/aiue/ 或 /aiueo/，未给出的元音不参与校准。两个声音使用相同歌曲和音符编号的参考，每次都重新计算私有参数。另用前 17 首 JSUT 的真实演唱建元音模板，按音区分类，只参与评分。

以[乐谱预测器](score-acoustic.md)输出的韵腹**中间** 80 ms 作答，与真实歌手的稳定片段比较，不要求同一绝对时刻。谱形误差为去均值的 32 点包络 MAE。配对胜率统计两对输出与两位真人的正确配对总误差小于交换配对的比例，平局计半。对比幅度是两路输出之间的谱形 MAE。每个音符先对参考组取平均，再在歌曲内平均，最后每首歌一票。没有把重复抽样当成更多独立证据。两位歌手录音链路和发声方式仍混杂，配对胜率不能用作说话人识别准确率。

五首验证曲共 281 对。直接偏移、频率伸缩均见[声库迁移](bank-transfer.md)。缩减法用 [VocalSet 训练歌手](singer-prior.md)学到的两个系数混合同音高处的参考残差均值和本元音残差。条件是元音是否已见以及参考个数。此处只读系数表，不调用神经频带修正。后者在验证组的四参考误差为 4.492 dB，未优于系数表的 4.479 dB。

| 条件 | NIT 误差 dB | JSUT 误差 dB | 配对胜率 | 对比幅度 dB | JSUT 元音命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无参考 | 2.599 | 5.177 | 50.0% | 0 | 99.8% |
| 四参考，伸缩 | 3.642 | 4.949 | 96.2% | 4.567 | 85.6% |
| 四参考，偏移 | 3.578 | 4.853 | 96.0% | 4.286 | 89.6% |
| 单参考，缩减 | 3.022 | 4.872 | 88.7% | 2.248 | 91.6% |
| 四参考，缩减 | 2.996 | 4.479 | 96.0% | 2.661 | 97.6% |
| 五参考，缩减 | 3.018 | 4.428 | 96.6% | 2.823 | 97.0% |

[波形复测](../experiments/parallel_wave.py)只取前四组参考，固定 8k 步 V2.1 和噪声，合成每个目标的 240 ms 片段，取中间 80 ms 复测。渲染不使用真值相位、残差、实唱基频或位置。四种条件的 JSUT ±50 音分命中均为 99.85%，相对模型规划的音高测量，未检出计失败。

| 波形 | JSUT 误差 dB | 配对胜率 | 对比幅度 dB | 元音命中 | /o/ 误差 dB，57 对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无参考 | 5.003 | 50.0% | 0 | 95.4% | 4.692 |
| 四参考，伸缩 | 5.003 | 93.2% | 3.507 | 79.8% | 4.857 |
| 四参考，缩减 | 4.580 | 94.6% | 2.031 | 94.7% | 4.295 |
| 五参考，缩减 | 4.502 | 95.3% | 2.240 | 94.9% | 3.962 |

真人对比幅度 5.591 dB。缩减法能使五首的 JSUT 误差都下降，同时把 NIT 输出拉离本来就接近的目标。幅度偏小，元音命中高也可能来自保留群体模板。锁定五个控制帧对照和上述四个波形对照复核末四首。不能据这两位真人的结果替换日语角色声库的默认设置。

~~~powershell
$models = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt","--singer-prior","outputs/singer/chosen/singer.pt")
python experiments/parallel_identity.py @study @models --split valid --arms warp4 additive4 pooled1 pooled4 pooled5 scalar1 scalar4 scalar5 filter1 filter4 filter5 --out outputs/jsut-local/shrink.json
python experiments/parallel_identity.py @study @models --split test --arms warp4 additive4 scalar1 scalar4 scalar5 --out outputs/jsut-local/identity-test.json
foreach ($part in "valid","test") {
    python experiments/parallel_wave.py @study @models --checkpoint outputs/v2/pilot23_200x64/best.pt --split $part --out "outputs/jsut-local/wave-$part.json"
}
~~~

## 四首留出曲复核

按提交 `cc88ceb` 复核。两位歌手的稳定元音有 296 对，其中 212 对音高接近。四首各 23、88、81、20 对。表中 JSUT 误差同时报告控制帧和波形，右侧各列均为波形。真人对比幅度 5.423 dB。

| 方法 | 控制帧 dB | 波形 dB | 配对胜率 | 对比幅度 dB | 元音命中 | /o/ 误差 dB，29 对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 无参考 | 5.043 | 4.857 | 50.0% | 0 | 95.7% | 5.034 |
| 四参考，伸缩 | 4.761 | 4.838 | 93.6% | 3.448 | 83.8% | 5.350 |
| 四参考，缩减 | 4.327 | 4.434 | 93.9% | 2.020 | 97.8% | 4.679 |
| 五参考，缩减 | 4.297 | 4.370 | 94.6% | 2.190 | 98.3% | 4.375 |

偏移四参考和缩减单参考的控制帧误差为 4.672 和 4.661 dB。缩减四参考的波形误差逐曲降低 0.444、0.428、0.326 和 0.492 dB，NIT 误差从 2.943 升到 3.157 dB。只对 JSUT 目标比较自身参考与 NIT 参考，正确者占 82.4%，差值 0.619 dB。各方案实测音高 ±50 音分命中同为 99.59%，均未出现整八度误差。只测稳态，不能推及长音连接、整首发音或角色相似度。对同一套四元音缩减法，[在 UTAU 里让目标元音逐一缺失](bank-transfer.md)的结果不同。
