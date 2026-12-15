# 与 UTvTU 现有重采样器的数值对照

本次调用本地 UTvTU 开发版中 `OpenUtau.Core.Render.Worldline.Resample`。它是 Classic 渲染路径可选的 Worldline 单音重采样器。评估不经过音素器、wavtool、拼接、混响和宿主混音。没有启动编辑器或修改 UTvTU。这里没有运行原版 UTAU 的 resampler，也没有比较 Worldline-R 或 R1.1 整句渲染器。只用此对照定位差距，不能作为超过原版 UTAU 的证据。

## 对照边界

- 使用本地 `UTvTU-NEXT`，只读核对提交 `7abaf22a` 对应的 `OpenUtau.Core/Render/Worldline.cs`。调用已有的 `work/baseline-check` 编译产物，精确版本以二进制指纹为准。未独立复现该宿主构建。核心程序集 SHA-256 为 `e29757f04e3ca2573cf723c514ecf17a6da56863eea650f94fd2e4372ba86ba6`，x64 worldline.dll 为 `e63f495978ff43ed3b65581a02cb3cdd28074db87e5952e6594945292f10a396`，后者与同目录树已跟踪的运行库相同。
- [C# 测试程序](../experiments/worldline/HostProbe.cs)只构造这一函数读取的参数。使用平直音高、速度 100、音量 100、颤音调制 0、无额外 flags 和表情曲线，保留 Worldline 的默认自动增益。测试了合成 250 Hz 输入，目标依次 220、440、220 Hz，峰值频率与长度均符合预期。
- [つくよみちゃんUTAU音源（CV.夢前黎）](v2-corpus.md)，没有 .frq。八个音阶或表情层各有五个独立元音作模板、二十个带 k/s/n/m 的发音作查询。原来的 [V2 元音面板](v2-pilot.md)固定原音频 SHA-256、别名、采样起止点、先行发声和目标音高。对 40 个模板和 160 个查询均做 −12、0、+12 半音测试，共 600 次重采样，不保存音频。
- 输入保留实际 OTO 的采样区间、辅音和先行发声。请求原区间的时长，关闭额外延长。以宿主 44.1 kHz 网格向上对齐到一采样点内。将输出按[同一 FIR](v2-corpus.md)升至 48 kHz，尾部最多去除两个多出的采样点。V2 使用既有单音乐句的淡入淡出、预处理器与振荡器。Worldline 从整条 WAV 分析音高，V2 从切出的声库区间分析。这是两种实际处理流程的比较，不能归因于单一模块。
- 去除先行发声后测波形音高。每档 4,241 个检测窗，未检出计失败。元音检索沿用 200–4,000 Hz 相对能量描述符和五选一的平均绝对距离。先用各自输出的元音建立模板，再固定使用原录音作为模板。通过[配对脚本](../experiments/worldline_reference.py)核对录音、计分分母和原音检索结果。

## 结果

下表 V2 对照为首轮 8,000 步权重和低速相位校正，尚未加入后续训练与包络修正。

| 移调 | Worldline 音高命中 | V2 音高命中 | 各自模板 Worldline / V2 | 原音模板 Worldline / V2 | 原音模板改善 / 退步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| −12 半音 | 4,218 | 4,238 | 152 / 149 | 151 / 148 | 2 / 5 |
| 0 | 4,213 | 4,239 | 152 / 148 | 152 / 147 | 1 / 6 |
| +12 半音 | 4,169 | 4,236 | 137 / 138 | 114 / 131 | 18 / 1 |

Worldline 升八度有 2 个八度误判，V2 有 3 个。固定原音模板时，V2 在标称音高损失的六例全部被检索为「う」，分别是 そ弱、ま深、き明、け明、ね明、ま明。降八度时损失其中五例。它们集中在表情层，因此同时关注包络形状和层间差异。单一声库、多个相邻时间窗、反复使用同一模板均会造成统计相关。以上命中计数只作开发诊断。

## 本地复算

使用自己信任的本地宿主构建以及已获许可的声库。开发机为 Windows x64，.NET SDK 9.0.321。测试程序不随训练包分发。以下命令从 UTVocal 根目录开始。构建目录和报告位于本项目的 outputs。

~~~powershell
$hostDir = (Resolve-Path ../UTvTU-NEXT/work/baseline-check).Path
$artifacts = Join-Path (Get-Location) "outputs/host"
Push-Location experiments/worldline
try {
    dotnet build HostProbe.csproj -c Release --artifacts-path "$artifacts" --disable-build-servers -p:HostDir="$hostDir"
} finally {
    Pop-Location
}
python experiments/worldline_reference.py --host "$hostDir" --vowels outputs/v2/anchor/ksnm.json --out outputs/check/host.json
~~~

后续对相同面板的其他模型使用 `--previous outputs/check/host.json` 替代 `--host`，同时更换 `--vowels` 与输出路径。该方式不重新调用宿主。
