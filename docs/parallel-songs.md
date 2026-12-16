# 同一批日语乐谱，换一位演唱者

## 资料与边界

使用 Shinnosuke Takamichi、Naoko Tanji、Hiroshi Saruwatari 发布的 [JSUT-song](https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song)，按官网要求引用此页。只用于本地非商业研究评测。录音及派生目标不再分发，不加入训练、发行权重或独立算力包。商业使用需要另行联系作者。原谱来自[名古屋工业大学 NIT SONG070 F001](pretrain.md) 的 HTS 2.3 演示子集。

[准备程序](../experiments/jsut_pairs.py)核对两份官方 ZIP 的 SHA-256，只在内存读取指定成员。JSUT-song 有 27 份单声道 48 kHz 录音和 26 份带演唱时长的 HTS 标注。045 缺时长标注，录音 50.89 秒，原谱对应录音 148.80 秒，故排除。NIT 的 022、025、048 和 050 没有对应 JSUT-song 录音。其余 26 对共 5,114 个音素，音素顺序和每行 MIDI 全部一致，时长差均在 5 ms 内。只从 NIT 取谱面起止，从 JSUT-song 取独立实唱起止。未用实唱边界调整输入时间或做全曲平移。

按原谱曾在 NIT 的用途分为 17、5、4 首。新演唱者的全部录音均未参与拟合或选型。只将 020、023、030、063 四首称为**演唱者和谱面同时留出**。此称呼限于音高、时序和乐谱到声学量的预测网络。编解码器预训练读过全部 31 首 NIT 波形，两位演唱者的录音条件也不同。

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
