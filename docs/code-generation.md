# 没有原唱时，如何生成 48 kHz 残差

[编解码器](pretrain-results.md)能接收每秒 200 个 64 维局部向量 Z。查样合成时可以保留原始 Z。[纯谱面合成](score-acoustic.md)拿不到目标发音的录音和相位。这里检验由预测声学控制生成 Z，以及按目标 F0 补充高次谐波的效果。代码提供可选实现，默认仍使用按频带着色的噪声。

## 隐变量和音高

第 94,000 步的最佳权重中，真实 Z 在 64 段验证歌声的残差谱收敛误差中位数为 0.1878。换全零、时间错位和着色噪声后，分别升至 0.7609、0.8395 和 0.8858。单纯重建确实依赖 Z。与[早期编码器诊断](v2-latent.md)相同的读出实验在 105 条 LEM 真实录音上得到音高 R² 为 0.317。编码时只保留控制、只保留掩蔽复谱时分别为 0.755 和 0.166。解析信号完整 Z 的 R² 高达 0.979。禁止直接读取显式 F0 也没有消除隐含线索。局部 Z 不适合当作全局歌手身份。

- 固定同一编解码器，从[训练组](v2-corpus.md)抽 8,192 个 0.96 秒片段，来自 2,829 条录音或合成材质。只含 VocalSet 训练歌手、Lux 和训练材质，排除 NIT 及所有验证、测试组。训练时按批次检查 PCM 对应的控制。码本统计量只由训练裁窗计算。NIT 的波形曾用于编解码训练，其整曲分组只能评估从谱面生成的迁移效果。
- [预测器](../utvocal/latent.py)将 20 ms 块内的四个向量按时间展开，显式 F0 完全从输入去掉。其余控制进行标准化，Z 使用训练集协方差白化。所有方法复用相同低频载波和解码器。修改音高时保持随机种子和其他控制不变，可以重用生成的 Z。
- 两个网络各 5,000 步，内部宽度 128，四个时序块。高斯预测器输出条件均值及对数方差，292,352 个参数，耗时 104.5 秒。条件流匹配用标准噪声和真实 Z 的三角插值，拟合角度方向的速度，309,952 个参数，耗时 92.7 秒。中点法每步调用网络两次，flow8 共四步、八次求值。显存峰值均约 771 MiB，仅计 PyTorch 分配。
- [高次谐波模型](../utvocal/upper_prior.py)从同一批片段估计 6.5 至 20 kHz 的五档周期能量占比。强度门限制比例，显式 F0 只进入振荡器。生成时按功率混合高频残差与谐波，校准重叠相加后的频带能量。无周期控制时保持输入不变。55,493 个参数，宽 64、三层时序块、固定 3,500 步，耗时 79.1 秒。标注提取和完整性核验另用 CPU 466 秒。

## 给定实测控制时的上限和差距

[裁片评估](../experiments/check_latent.py)按录音固定一个 1.2 秒窗口，三次随机抽样先取均值，表中为各录音的中位数。峰值另取三个种子的最大值。载波相位对齐原音仅用于隔离残差影响，生成器不接触相位。下表为五位保留歌手的 320 条不同录音。

- 频带误差为残差按 40 ms 汇总的 12 档对数功率 MAE。细谱差为平均细谱归一化后的总变差距离。全波形 SC 为含载波波形的幅度谱相对二范数误差。均越小越好。
- 高频误差为残差中 6.5 至 16 kHz、靠近目标谐波的能量比例与原残差比例的绝对差。50 ms 窗每 20 ms 取一次，周期强度超过 0.9、F0 跨度小于 60 音分、频率在 120 至 1,200 Hz 且参考高频能量足够。303 条录音共 9,443 窗。其余 17 条不计此项，保留其他指标。

| 方案 | 频带 dB | 细谱差 | 高频误差 | 全波形 SC |
|---|---:|---:|---:|---:|
| 着色噪声 | 1.346 | 0.432 | 0.188 | 0.1791 |
| 频带能量再平衡 | 1.187 | 0.433 | 0.187 | 0.1791 |
| 全零 Z，经解码器 | 0.947 | 0.340 | 0.189 | 0.1783 |
| 白化空间独立抽样 | 1.048 | 0.423 | 0.188 | 0.1788 |
| 条件高斯均值 | 6.591 | 0.699 | 0.189 | 0.1785 |
| 条件高斯抽样 | 0.948 | 0.408 | 0.188 | 0.1786 |
| 流模型 2 次 | 0.937 | 0.390 | 0.189 | 0.1782 |
| 流模型 4 次 | 0.848 | 0.377 | 0.189 | 0.1784 |
| 流模型 8 次 | 0.775 | 0.363 | 0.189 | 0.1783 |
| 流模型 8 次加训练集固定周期比例 | 0.741 | 0.362 | 0.142 | 0.1782 |
| 流模型 8 次加预测周期比例 | 0.749 | 0.364 | 0.095 | 0.1782 |
| 流模型 8 次加实测周期比例 | 0.750 | 0.364 | 0.071 | 0.1782 |
| 真实 Z | 0.336 | 0.018 | 0.008 | 0.1691 |

流模型八次相对着色噪声在 310/320 条录音降低频带误差。配对均差 −0.588 dB，歌手内按录音重采样的 95% 区间为 [−0.625, −0.550]。在此基础上增加高频预测，谐波附近能量比例的中位误差从 0.189 降到 0.095。在验证歌声上为 0.201 降到 0.100。加入真实周期比例后仍有差距，说明需要同时改进谐波的频率、能量分布和合成方法。

仅输出均值的频带误差很高，可能与随机相位相抵有关。全零 Z 在一些指标同样有竞争力，解码器仍能利用控制和噪声。残差频带有改善时，全波形误差也可能基本不动。因此暂不把增加网络求值次数设为所有声库的默认选项。

32 个测试材质裁窗上，全波形 SC 从着色噪声 0.846 降到流模型八次的 0.681，零 Z 为 0.662，真实 Z 为 0.278。测试材质没有合格高音窗，加入周期预测后各指标不变。验证材质的 16 个合格裁窗中，周期比例预测仍有较大误差。验证材质整体频带误差从 1.615 增至 1.904 dB。无生物参考的明确共鸣和瞬态仍优先采用实测 Z。

## 给定纯谱面时的实际收益

[整曲复核](../experiments/score_power.py)固定 [NIT 声学模型](score-acoustic.md)和自动音高，使用真实谱面和统一帧数，不输入实测相位、时长标签、原始轮廓或编码 Z。高频能量在两份完整波形上分别按实测 F0 和命令 F0 测量，保留原音稳定有声、响度和高频能量足够的固定窗口，再按歌曲等权求误差。此处的测量包括完整波形，定义不同于上表。六首验证歌有 7,270 窗，六首测试歌有 9,455 窗。

| 测试分组 | 合成高频比例 | 高频比例误差 | 元音包络 dB | 五选一 /702 | 音高命中 /22,591 | 八度错 |
|---|---:|---:|---:|---:|---:|---:|
| 着色噪声 | 0.307 | 0.359 | 3.118 | 652 | 22,277 | 0 |
| 着色噪声加预测周期比例 | 0.770 | 0.211 | 3.055 | 652 | 22,277 | 0 |
| 流模型 8 次 | 0.305 | 0.361 | 3.106 | 652 | 22,281 | 4 |
| 流模型 8 次加预测周期比例 | 0.768 | 0.211 | 3.045 | 652 | 22,281 | 4 |

真实测试歌高频比例均值为 0.647。补高次谐波将低估变为高估，仍高约 0.12。验证集流模型误差从 0.332 降至 0.227，其中有一首反而上升。使用预测控制后模型偏强，不能把实测控制下的改善比例直接推广到乐谱。流模型的高频收益和额外算力开销也要与着色噪声加预测比例直接比较。

## 复算

以下命令采用[已审计的语料](pretrain.md)、[最佳编解码器](pretrain-results.md)及纯谱面声学权重。模型仅用于相同指纹的编解码器。保存文件、检查点和语音数据在本机，仓库只提供代码。各方案使用配对随机种子。再次运行请另选输出目录。

~~~powershell
$root = "outputs/latent/main"
$codec = "outputs/v2/continued/best.pt"
$source = @("--data","data/v22_corpus","--features","data/v23_features")
$device = @("--device","cuda")
$gauss = "$root/gaussian/predictor.pt"
$flow = "$root/flow/predictor.pt"
$upper = "$root/power/upper.pt"
python experiments/latent_data.py @source @device --checkpoint $codec --out "$root/store"
python experiments/train_latent.py @device --data "$root/store" --kind gaussian --out "$root/gaussian"
python experiments/train_latent.py @device --data "$root/store" --kind flow --out "$root/flow"
python experiments/upper_data.py @source --codes "$root/store" --out "$root/upper"
python experiments/train_upper.py @device --codes "$root/store" --labels "$root/upper" --out "$root/power"
$models = @("--timing","outputs/performance/attackV2/timing.json","--tuner","outputs/pitch/nit2/tuner.json")
$acoustic = @("--frame","outputs/performance/frameA/acoustic.pt","--temporal","outputs/performance/temporalA/acoustic.pt")
foreach ($split in "valid","test") {
    $limit = if ($split -eq "valid") {32} else {64}
    python experiments/check_latent.py @source @device --checkpoint $codec --gaussian $gauss --flow $flow --limit $limit --split $split --out "$root/$split.json"
    python experiments/check_upper.py @source @device --checkpoint $codec --panel "$root/$split.json" --flow $flow --prior $upper --out "$root/power/$split.json"
    python experiments/score_power.py --raw data/raw --data data/performance23 @models @acoustic @device --checkpoint $codec --flow $flow --upper $upper --split $split --out "$root/songs-power-$split.json"
}
python -m utvocal score-render examples/sora.ust outputs/flow-report.json @models @acoustic @device --checkpoint $codec --texture flow8 --code-model $flow --upper-model $upper
~~~

只补高频时，保留 `--upper-model`，去掉 `--texture flow8 --code-model $flow` 即可。两项都关闭时与旧默认路径相同。高频开关只用于纯谱面分支。已有发音里的原始高次谐波用[专门的移调算法](v2-upper-pitch.md)处理。
