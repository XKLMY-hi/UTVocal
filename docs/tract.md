# 从不同音高的少数元音估计音色

## 要解决的偏差

同一歌手在高音上可测到的谐波更稀。V2.1 分析在相邻谐波之间插值，并把第一谐波幅度延伸到低频。在 A4，125、250、375 Hz 三个谱点都会取自 440 Hz，不能当成三条独立的声道证据。另一个混淆来自采样。两位日语歌手的训练稳定元音音高中位数相差约 11.5 个半音，按音高直接求群体均值容易同时换掉歌手。

[模型](../utvocal/joint/tract.py)把每个元音表示为随目标音区变化的群体均值，加一组固定的 32 点个人谱差。五元音共 160 个数。表示量不包含歌手编号。预处理先计算实际来源 F0 对应的观测矩阵，拟合个人谱差。预测只需要这组数和指定目标音区。两个版本对谱点采样方式有不同假设。

- `plain` 只有去均值，忽略谱点的采样过程。
- `harmonic` 先在谐波频率上取样，再按 V2.1 的频率位置插值和去均值。对没有证据的低频用先验补足。

[拟合程序](../experiments/fit_tract.py)使用[原始 VocalSet 1.1](v2-corpus.md)训练分组 13 人、5,472 个普通唱法稳定观测。谱面按 MIDI 42、51、60、69、78、84 六个节点线性插值。每人每个元音单独加一个带惩罚项的未知偏移，先从正规方程消去它，再对不同人等权汇总。推理文件仅带群体曲线和先验。个人偏移用相关频带的高斯先验，允许共用的谱形、元音特有的谱形、共鸣频率平移的一阶近似、对比度变化。这里没有实际生理声道长度的测量。

[日语校正](../experiments/japanese_field.py)只用 [NIT 和 PJS](joint-data.md) 训练歌曲中稳定的 80 ms 元音。各自求出五元音谱差，减掉五元音的平均值，减少共享录音条件的影响。选型时每次只用其中一人校正，在另一人身上测量。两人的实测结果都属于开发集。后续对外部日语歌手采用两人等权的校正项。

## 选择及冻结

[数值比较](../experiments/measure_tract.py)在每人内部用一组琶音录音预测另一组音阶录音，源档与目标档不同，测试不读取目标的实测 F0。参考为每个元音在来源音区的平均观测。目标为对应独立档位的五元音平均谱。四参考在每个任务里彻底移除目标元音，再判断预测离哪个目标最近。矩阵降阶加速得到的结果需与剔除该元音后重新求解一致。五参考可直接使用跨档同元音。这里的命中度量谱形可分性，不能代替听感和语音识别。

- 13 人逐人留出比较 10 组先验，权衡缺元音、跨十二半音以上及参考音区敏感性。采用共享与独立标准差各 4 dB、观测噪声 5 dB、频移 0.10 八度、对比度 0.07。两名验证歌手上，完整五参考的 `plain` 误差 3.912 dB，`harmonic` 3.840 dB。四参考相应为 3.974 和 3.905 dB。13 人留一结果更偏向 `plain`。两种都保留。
- 日语两人交替留出，参考与查询在同一人内按不同训练歌曲再分两半。四参考 `harmonic` 的日语校正系数取 0、0.5、1 时，误差 4.921、4.220、4.248 dB，命中 55.6%、78.5%、76.4%。选择 **0.5**。这是跨语料校正，不能归因于某个物理参数。对五参考，0.5 校正后跨十二半音以上的误差由 4.329 降为 4.191 dB。对照时保留简单偏移和直接复用。
- 在以下配置冻结后，再用[音高探针](../experiments/probe_tract.py)检查五名历史保留歌手，另用[迁移对照](../experiments/transfer_field.py)检查未参与拟合的 ACV-001 及[蠱毒企画本地个人非商业研究](kodoku.md)。已有评测历史的声源不能称为全新封闭测试。预先保留 `plain` 和 `harmonic`，后者作为主实验。干扰歌手在同组、同音区和同元音条件下比较。报告四参考与五参考、跨八度时 /i/ 和 /u/、固定目标下的来源波动、跨歌手辨识以及重新读出来源音高的风险。

本机冻结文件 SHA-256 分别为 `64290f7871fa3a5dc5ee9c0b327397b803b82acff03b66e0aae47693f5f2326e`（原始谐波模型）、`b1183fee3ee3be54ab89a5d2c2a58843ec8b9abf6970c40480f14cbe130e6200`（直接版）、`c813231561459361760a10b05f1d9063d5b47a97aa8e1b8e3a4cd8cb90ea92d1`（日语半量校正谐波模型）。

## 复现

需先按[歌手先验](singer-prior.md)得到两份观测表，按[联合数据](joint-data.md)得到各自缓存。以下均用新目录和新报告文件。最后一条另需[蠱毒实验](kodoku.md)的本地许可条件、数据、`$models` 和 `$acoustic`。

~~~powershell
$dev = "outputs/singer/dev.json"
$held = "outputs/singer/reserved.json"
$f = "outputs/joint/fieldB"
$j = "outputs/joint/jpB"
python experiments/fit_tract.py --data $dev --out $f --shared 4 --local 4 --noise 5 --stretch .10 --contrast .07
python experiments/measure_tract.py --data $dev --joint data/joint-A --models $f --split dev --out "$f/dev.json"
python experiments/probe_tract.py --data $dev --models $f --out "$f/probe-dev.json"
python experiments/japanese_field.py --data $dev --joint data/joint-A --models $f --out $j
python experiments/measure_tract.py --data $dev --joint data/joint-A --models $f --split reserved --reserved $held --out "$f/reserved.json"
python experiments/probe_tract.py --data $dev --models $f --reserved $held --out "$f/probe-reserved.json"
python experiments/transfer_field.py --joint data/joint-A --fields $j --data data/eval-kodoku-v2 @models @acoustic --prior outputs/singer/chosen/singer.pt --out outputs/joint/external-B.json
~~~
