# 只用导入的元音校准谱形

[声库实测](joint-bank.md)的主要退化集中在同一套连续音库。原来的[谱模型](tract.md)用频率方向的一阶导数近似共鸣位置改变。以 NIT 单人声学先验的预测为参考，つくよみちゃん的八层五元音各自拟合的频率伸缩系数约为 1.42 到 1.60。这样大的位移很难靠局部线性近似补偿。这项系数衡量两个频谱的配准程度，不能据此推断生理声道长度或声库是否做过特定后期处理。

## 导入时做什么

1. [公共元音表](../experiments/make_atlas.py)在 MIDI 36 到 84 上，用原有的 NIT 双模型生成日语孤立元音，保留中间 80 ms 的平均包络。表内没有个人声库录音。每个声库只在导入时读取公共表。
2. [估计器](../utvocal/joint/scaling.py)先按实测音高的三半音档和元音平均，每格等权。在原有的伸缩候选中同时估计一组共享的频率比例和对比度。对组内所有元音采用同一个变换，连缺失元音也使用它。
3. 在固定 MIDI 54、57、60、63、66、69、72、75 上，把变换后的目标和原先验之差通过谐波观测矩阵做带 0.08 正则项的最小二乘投影。得到 5 × 32 的新先验中心。用已有参考的投影残差作高斯更新，观测权重为 4。仍只保存同格式 160 个去增益系数、覆盖计数、谱模型指纹和版本。没有把来源音高写进个人参数，**也不能由此保证参数不含可读出的音高线索**。
4. 是否使用上述修正由参考内部决定。有至少三个不同元音时，依次从全部档位去掉一个已有元音。比较原方法和新方法在这个元音上的平均绝对谱误差。只有平均改善超过配对差值的一个标准误时才采用新方法。样本少、各轮高度相关，这是复杂度惩罚，没有显著性含义。少于三个或改善不稳时保留原先验。
5. 合成时 `mean75` 或 `mean100` 分别减去[逐元音平均偏差](connected-singing.md)的 75% 或 100%。不冻结元音内部的时间变化，也不修改 F0。全部选项都使用原来的模型权重。导入和渲染分别提供开关，未替换默认配置。

## 同一声库和跨档复测

[配对脚本](../experiments/bank_scaling.py)核对原报告的文件、模型和代码指纹。先复算 6,600 个原方案对照，所有分类、周期有效性、音高计数都相同，包络误差最大数值差 0.00000655 dB。同样只用 [TYC 和 Chiaki](v2-corpus.md)独立孤立元音做支持，另录的 495 个 CV 只给计分器。全部 48 kHz 解码，详见[固定测量](joint-bank.md)。原调 495 条的支持集只含同档，跨档统计仅来自四个普通音阶的 660 次预测。两栏波动和误差的单位均为 dB。

| 每层参考 | 方法 | 原调 /495 | 原调误差 ↓ | 升八度 /495 | 跨档 /660 | 跨档误差 ↓ | 来源波动 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | 旧频率伸缩 | 410 | 5.173 | 316 | 531 | 5.851 | 2.356 |
| 4 | 原先验 mean75 | 121 | 7.867 | 97 | 124 | 8.468 | 1.131 |
| 4 | 原先验 mean100 | 129 | 7.698 | 91 | 135 | 8.267 | 1.305 |
| 4 | 参考内选择 mean75 | 384 | 5.356 | 295 | 497 | 5.922 | 2.070 |
| 4 | 参考内选择 mean100 | 420 | 5.257 | 325 | 546 | 5.833 | 2.299 |
| 5 | 旧频率伸缩 | 452 | 4.638 | 369 | 555 | 5.804 | 3.562 |
| 5 | 原先验 mean75 | 394 | 4.918 | 295 | 516 | 5.450 | 1.878 |
| 5 | 原先验 mean100 | 425 | 4.691 | 328 | 567 | 5.234 | 2.151 |
| 5 | 参考内选择 mean75 | 443 | 4.817 | 338 | 558 | 5.699 | 2.877 |
| 5 | 参考内选择 mean100 | 454 | 4.817 | 368 | 576 | 5.839 | 3.172 |

四参考选择 mean100 对比原先验 mean75，在原调 495 个问题上修回 302 个，损失 3 个。每个音符八个音高读数，所有方法、各档共用相同分母，3,960/3,960 和 5,280/5,280 均在给定曲线的 ±50 音分内。

- 八个连续音层在全部 48 组支持条件选择频率伸缩，单音层六组均不选择。四参考原调分别由 67/440 到 368/440、54/55 到 52/55。强制伸缩加 mean100 会使单音层降至 44/55。对严格跨档、原调与另外三种风格的检索应分开判断。
- 相比旧伸缩，四参考原调命中只多 10 个，平均误差还高 0.084 dB。五参考跨档时，原先验 mean100 反而更稳定。参考内部选择专门检验缺失元音，不能替代真正跨档的验证。
- 四参考原调 /i/ 69/99、/u/ 82/99，升八度各降至 19/99、38/99。五参考升八度也只有 47/99、35/99。大幅移调时仍有明显损失。校准器是在已知退化后开发的，同一组固定声库的回归结果不能当成全新的盲测，更不能用来推断主观质量。

## 隐藏整个音高档再合成

[独立程序](../experiments/scale_holdout.py)沿用[多音阶测试](register-profile.md)的原始分组和计分基准。先去掉一整层，四参考时在剩余各层再去掉请求元音。采用 94,000 步解码器、Flow8 和高次谐波预测，合成完整的 800 ms 片段。相较旧表，解码和残差方式已有改变，所以同时用相同流程重跑旧线性插值。LEM 是 wik_wav 的 CC BY 4.0 原始日语录音，一人三种发声设置、七档音高。TYC 四档普通音阶的 20 个目标来自 220 条独立 CV。

| 每层参考 | 方法 | LEM 元音 /105 | 设置 /105 | LEM dB ↓ | TYC 元音 /20 | TYC dB ↓ |
|---|---|---:|---:|---:|---:|---:|
| 4 | 旧线性 | 63 | 52 | 4.951 | 18 | 4.406 |
| 4 | 原先验 mean100 | 67 | 45 | 5.165 | 5 | 7.600 |
| 4 | 参考内选择 mean100 | 75 | 51 | 5.052 | 19 | 4.594 |
| 5 | 旧线性 | 98 | 83 | 3.813 | 17 | 3.818 |
| 5 | 原先验 mean100 | 96 | 78 | 3.899 | 20 | 3.426 |
| 5 | 参考内选择 mean100 | 95 | 81 | 3.892 | 20 | 3.866 |

音高保持 840/840 和 160/160。LEM 在缺元音时有更多命中，设置识别与平均误差仍略逊旧线性。五个元音齐全时没有稳定优势。保留旧方法供已录全的多层声库比较。

## 复核和使用

沿用[固定面板](joint-bank.md)中的 PowerShell 变量和报告。LEM 需要 PyArrow 及固定版本的原始数据。公共表 SHA-256 以 `e3bd065de042` 开头。

~~~powershell
$atlas = "outputs/joint/atlasA.json"
python experiments/make_atlas.py @old @clock --out $atlas
python experiments/bank_scaling.py @banks @clock @joint @dec --device cuda --atlas $atlas --previous outputs/joint/cross-bank-A.json --out outputs/joint/scaled-bank-A.json
python experiments/scale_holdout.py @old @clock @joint @dec --device cpu --atlas $atlas --tyc data/tyc --lem data/raw/lem/train.parquet --out outputs/joint/scale-hold-A.json
~~~

[导入和预推理](../utvocal/joint/options.py)在已有命令上增加两个独立选项。下例故意不提供 /u/，另用[联合音高模型](joint-pitch.md)预推理。双端点版本 `style.json` 可配 `--connection-style 0.5`，范围 0 到 1。传给渲染器的仍是绝对音分，保留原时序与基准调教器指纹，避免重复调教。

~~~powershell
$folder = "outputs/joint/bankB"
python -m utvocal joint-profile data/tyc "$folder/partial.json" --field outputs/joint/jpB/harmonic-0.5.json --atlas $atlas --suffix _G4 --vowels aieo
python -m utvocal score-plan examples/sora.ust "$folder/preview.json" @clock --intonation outputs/pitch/jointA/pooled.json --breath-model outputs/joint/breathA/breath.json
python -m utvocal score-render examples/sora.ust "$folder/result.json" @clock @joint @dec --texture flow8 --profile "$folder/partial.json" --pitch "$folder/preview.json" --anchor mean100 --device cuda
~~~
