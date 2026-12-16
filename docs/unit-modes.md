# 同一声库里的乐音与敲击

`unit-modes` 给每个 WAV 的有效区间建议一种合成方式。在一份声库里，持续的乐音跟随音高，短促噪声保留材质。一个区间有多个别名时只选一次。它按声库作者定义的发音选样，属于神经重合成分支。当前不从纯物体录音猜读音。

~~~powershell
$bank = "voicebanks/MyBank"
python -m utvocal unit-modes $bank outputs/unit-modes.json
python -m utvocal plan $bank examples/sora.ust outputs/notes.json --unit-modes outputs/unit-modes.json
python -m utvocal render $bank examples/sora.ust outputs/units.wav --checkpoint outputs/v2/continued/best.pt --unit-modes outputs/unit-modes.json --pitch outputs/notes.json --expressions examples/sora.expression.json --material-effects --retune-upper --cache outputs/units-cache --peak-dbfs -1
~~~

使用声库实际有的歌词。检查 JSON 中的 `review` 及建议值，可以直接编辑 `mode` 为 `pitched` 或 `material`。不要改其他字段。换 WAV、切片范围或别名后请重新生成。真正取用时验证录音哈希，已有缓存也一样。两个分支有各自的特征缓存。整库固定模式和零散采样索引仍可独立使用。

- 48 kHz 单声道，2048 点窗每 10 ms 检查一次。只统计活动帧。以相邻周期估计的置信度和跳动量检查连续性。短音要求大部分帧持续，较长的气流音允许断续稳定。短噪声里的共鸣、真实低声区气声和非常高的乐音都会导致误判。
- 预推理只把乐音交给自动音高模型，跳过敲击，整句时间不变。手改音高和唱法只进入乐音分支。材质默认仅接受力度。显式启用 `--material-effects` 后，材质可使用[五条非周期表情](v2-expression.md)。若一个 CV 的两个供体分属不同模式，则拒绝拼接。
- `--mode mixed` 仍指单个有音高的采样带有气流或噪声，可与按区间分配同时使用。它本身不选择敲击。

## 本机非商业检查

资料为 project UTAO! 的 UTAU 音源[ちくわ☆MARIKA](https://utao.jimdofree.com/無生物音源/ちくわ-marika/)及[アンネ・マティコート](https://utao.jimdofree.com/無生物音源/アンネ-マティコート/)，作者 へべす野（橘花黒汰，原名橘王子）。遵循[作者的无生物音源条款](https://utao.jimdofree.com/read-me-利用規約/無生物音源-利用規約/)，只做本地数值检查，不用于训练或发布。检查只取原音设置和录音，排除随附示范曲。规则在这两库上开发，以下是回归结果。

第一库的 21 个区间中，16 段笛音分到乐音，5 段敲击分到材质，9 段标出需要复核。用「あ」「い」「う」三个带停顿的音符，各 0.5 秒、MIDI 67，直音预览。升高 300 音分后前两段都变化，第三段逐点不变。默认高度下，两个乐音与只用有音高分支完全相同，敲击与只用材质分支完全相同。逐一调节五条表情都改变了三段输出。这不能证明笛音的实际音高百分之百准确。第二库的 86 个区间全部保留材质，10 段标出复核。
