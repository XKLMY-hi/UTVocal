# 限制元音内缓慢的随机漂移

[上一版整曲实验](whole-variation.md)能匹配短时变化的分布，却会在不同随机种子间移动元音中心。训练集和参考不变，新增[三个整形方案](../utvocal/joint/short_variation.py)。用相同总功率，保留各元音相关性。对非零频率分别试全平、削弱 15 Hz 以下的缓慢漂移、偏向 25 Hz。原始模型、白噪声和无附加变化作为对照。每种方案有四个候选强度，均用四次随机生成评估。

按[验证集选参](../experiments/short_variation.py)，将短时变化的分布 CRPS、单次方向误差、单次幅度误差、不同种子的均值漂移和元音平均谱差分别乘 1、0.2、0.15、0.1 和 0.5 后相加。该权重是研究选择。NIT 和 PJS 先逐歌再逐人等权。选出 `shelf/1.0`，保留之前的 `trained/2.0` 作对照。冻结后在 21 首测试曲中，均值漂移由旧方案的 0.674 降到 0.264 dB，原样为 0.132 dB。

## 21 位保留歌手、101 份整曲

继续在[本地非商业评测资料](kodoku.md)上复核。总共 9,574 个可用元音窗，其中 9,192 个可作五选一。每位歌手重新生成一首基准曲的四个种子，复现原有分数后合并上次结果。表中各项按歌手等权，命中是四次结果的计数范围。它们是已用于诊断的保留歌手。

| 方案 | 变化 CRPS ↓ | 单次方向误差 ↓ | 平均谱差 dB ↓ | 种子漂移 dB ↓ | 元音命中 /9,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原样 | 0.743 | 0.872 | 5.044 | 0.100 | 8,027–8,035 |
| 旧方案 2.0 | 0.649 | 1.174 | 5.066 | 0.682 | 7,958–7,990 |
| 旧方案 1.0 | 0.656 | 1.046 | 5.054 | 0.496 | 7,993–8,016 |
| 白噪声 1.5 | 0.661 | 1.040 | 5.042 | 0.274 | 8,005–8,019 |
| 减缓漂移 1.0 | 0.655 | 1.037 | 5.036 | 0.244 | 8,027–8,046 |

新方案相对原样的变化 CRPS 在 21 人上均下降，但单次方向误差也在 21 人上升。逐帧谱差从 5.233 变为 5.250 dB。按歌手等权的元音命中率差 95% 重采样区间为 −0.163 至 +0.165 个百分点。发生变化的量级更接近真人，没有学到某次真实演唱的具体走向。未将该处理设为默认，也不能据此声称听感获胜。

用[前一轮](whole-variation.md)中定义的路径复算。复用训练参数和完整分组缓存，记录原始验证和对照文件的哈希。

~~~powershell
$prior = @("--valid","$motion/variation-A-valid.json")
python experiments/short_variation.py @raw @shared @newTime @revised @dec @prior --device cuda --out "$motion/short-A-valid.json"
python experiments/short_variation.py @raw @shared @newTime @revised @dec @prior --device cuda --test "$motion/variation-A-test.json" --calibration "$motion/short-A-valid.json" --out "$motion/short-A-test.json"
python experiments/held_short.py @fixed @shared @newTime @revised @dec --device cuda --held data/eval-kodoku-v2 --clock "$dir/clock-A.json" --calibration "$motion/short-A-valid.json" --history "$motion/held-A.json" --out "$motion/held-short-A.json"
~~~
