# 多音阶参考是否需要一条个人音区曲线

[现有表示](tract.md)的五元音共享一个群体音区模型，个人只保留 5 × 32 个与谱面独立的系数。这里检验同一个人升高一组音符时，是否还需要额外的个人谱形变化。**结果因声库而异，暂时保留为试验，不修改默认音色。**

## 表示和检验

- [导入程序](../utvocal/joint/register_response.py)在固定个人参数之后，估计每个元音每升一八度的 32 个谱差。先从实测中心化包络扣掉已有模型预测，再用同一个谐波观测矩阵和跨频带、跨元音的先验求正则化最小二乘。每个元音的音高以该元音的参考均值为中心。音域不足三个半音时增量为零。可显式允许缺元音从其他行的协方差借信息。
- 合成按**谱面音符号**查表。超出支持范围的个人增量钳在端点，离中心最多按 1.5 个八度计算。群体趋势仍正常变化。保持辅音的全局谱形参数不变。改手绘 F0 不会调用此查表。表里不含振荡器轨迹、原始音频或录音路径。
- [跨练习实验](../experiments/register_response.py)用 [VocalSet](v2-corpus.md) 的音阶和琶音互换参考与目标。移除整个目标音区，另做所有音区都去掉当前元音的四参考版本。至少要保留两个非空参考音区。所有模型预测都用目标档的**实测**音高求观测矩阵，该音高不参与拟合，故本实验只评估已知音高下的谱形。
- 在两名验证歌手上，根据五参考和四参考的歌手等权平均谱差，在 0.25、1、4、16 中选择先验精度系数 0.25。五选一要求同档独立真实五元音中正确元音的距离严格最小。以下命中按样本数，谱差按歌手等权。

| VocalSet | 五参考命中 | 五参考 dB ↓ | 四参考命中 | 四参考 dB ↓ |
| --- | ---: | ---: | ---: | ---: |
| 验证，静态 | 124/140 | 3.513 | 109/140 | 4.114 |
| 验证，加个人变化 | 128/140 | 3.185 | 108/140 | 3.950 |
| 测试五人，静态 | 313/375 | 2.902 | 254/375 | 4.474 |
| 测试五人，加个人变化 | 313/375 | 2.849 | 261/375 | 4.429 |

## 日语外部测试

[跨音区重测](../experiments/response_japanese.py)使用[相同的参考和独立目标](score-energy.md)。[LEM（wik_wav，CC BY 4.0）](https://huggingface.co/datasets/wik-wav/lem-singing-corpus)按三种发声设置分别在七个音阶中留一，つくよみちゃんUTAU音源（CV.夢前黎）在四个普通音阶中留一，后者每个真值用 11 个独立 CV 的平均谱形。有四个或五个元音类别，每类有多个音区的参考。使用 auxA、固定平音、Flow8 和功率限制。以下为完整 48 kHz 波形的测量。

| 素材 | 五参考命中 | 谱差 dB ↓ | 四参考命中 | 谱差 dB ↓ |
| --- | ---: | ---: | ---: | ---: |
| LEM，静态 | 95/105 | 3.809 | 76/105 | 4.960 |
| LEM，加个人变化 | 95/105 | 3.689 | 75/105 | 4.865 |
| TYC，静态 | 20/20 | 3.829 | 19/20 | 4.488 |
| TYC，加个人变化 | 20/20 | 3.890 | 18/20 | 4.600 |

LEM 的五参考设置检索从 82/105 变成 84/105，四参考从 50 变成 47。各行均对目标音高全部命中，LEM 每种条件 840 窗，TYC 每种 160 窗。TYC 在解码前的控制量上也有同方向的谱差退步。

[实唱反查](../experiments/paired_register.py)严格沿用[同一位配音者的两组实唱](paired-voice.md)和原始归属。使用 IrunaBara 发布的研究资料，夢前黎（Rei Yumesaki）免费提供研发用声音，模型输出均为合成声音，限本机内部数值研究。给定实唱时刻和音高，在每个位置更换一个元音并保持其他条件一致，以下只看**解码前**。另两种方法按各层参考的中位音高线性插值，或以四个半音为标准差的高斯权重混合。它们均保留静态辅音全局参数。

| 四层参考策略 | 真音反查 /152 | 其中 /a/ /71 | 合成查真人 /152 | 谱差 dB ↓ | MIDI ≤65 dB ↓ | MIDI >65 dB ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 静态 | 89 | 19 | 134 | 6.593 | 6.779 | 6.435 |
| 加个人变化 | 90 | 21 | 134 | 6.491 | 7.000 | 6.057 |
| 线性插值 | 86 | 23 | 137 | 6.848 | 7.563 | 6.238 |
| 高斯加权 | 90 | 18 | 133 | 6.562 | 7.046 | 6.149 |

上半区 82 个元音的误差下降，下半区 70 个反而升高。单纯让个人参数跟随音区，无法解释实唱 /a/ 的大部分误判。这些设置的优势不能从同一个人的两段演唱推广到其他声库。

## 复算

沿用[声库对照](joint-bank.md)的路径和[同人反查](paired-voice.md)的研究归档、CPU 基准及模板。这里的 `probe-all.json` 是 `--arm all --controls` 的输出。LEM 读取需要 PyArrow。

~~~powershell
$r = "outputs/initial"
$study = @("--field","outputs/joint/jpB/harmonic-0.5.json","--dev","outputs/singer/dev.json")
python experiments/register_response.py @study --out "$r/response-A-valid.json"
$chosen = @("--valid","$r/response-A-valid.json")
python experiments/register_response.py @study @chosen --reserved outputs/singer/reserved.json --out "$r/response-A-test.json"
python experiments/response_japanese.py --tyc data/tyc --lem data/raw/lem/train.parquet @clock @joint @dec --atlas outputs/joint/atlasA.json @chosen --device cpu --out "$r/response-jp-A.json"
python experiments/paired_register.py @banks @clock @joint @dec @pair @chosen --previous "$dir/paired-A.json" --inverse "$dir/probe-all.json" --device cpu --out "$r/paired-reg-A.json"
~~~
