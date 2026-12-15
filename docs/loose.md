# 从零散 WAV 到可编辑的乐句

[索引器](../utvocal/loose.py)适用于**每个文件一个发音或一个音效**。扫描只读 WAV，即使旁边有 oto.ini 或 prefix.map 也不会使用。日语模式把常见罗马字或片假名文件名转成平假名，例如 shi → し、KYA → きゃ。ko_C4 等带后缀文件保留原名，用户可在本地改别名。重复别名需要显式消歧。由文件名得出的标签不是语音识别结果。

~~~powershell
$bank = "data/my-wav"
$index = "outputs/my-bank/clips.json"
python -m utvocal loose $bank $index --japanese
python -m utvocal plan $bank examples/sora.ust outputs/my-bank/pitch.json --sample-index $index --tuner outputs/pitch/nit2/tuner.json
python -m utvocal render $bank examples/sora.ust outputs/my-bank/test.wav --sample-index $index --checkpoint outputs/v2/pilot22_200x64/best.pt --cache outputs/my-bank/cache --pitch outputs/my-bank/pitch.json --expressions examples/sora.expression.json --retune-upper --peak-dbfs -1
~~~

两步之间可以改 JSON。索引和特征缓存都应保存在原目录以外。写出时拒绝覆盖。读取索引时重扫当前文件列表并验证录音 SHA-256、采样率、长度、边界顺序与偏移合法性。更换录音需重建索引。编辑锚点后需重新生成音高计划，尤其是首音的提前量有变化时。

- 索引的 start_sample、anchor_sample、fixed_end_sample、end_sample 用**原文件的采样点**。从 0 计，结尾不包含在内。对应起点、元音对齐音符处、保护区末尾、可用区末尾。overlap_samples 表示与上一单元的交叠长度。
- 每 5 ms 一帧比较能量、周期置信度和七段频谱。先找到主要有声区域，再用内部稳定段作模板。日语阻塞或摩擦起音采用持续的有声能量上升。鼻音、滑音和闪音参考训练曲目中的起音时长中位数，/m n w/ 70 ms、/y/ 90 ms、/r/ 50 ms。局部信号与先验冲突时保留复核标记。
- flags 标出过短、过轻、多段、起音歧义、过长提前量或无可靠元音。静音等读入失败见 diagnostics。voiced_hz 只用于检查。最终旋律由乐谱与用户编辑决定。
- 无固定音高的素材可用 loose --material 配合 render --mode material。保留攻击瞬态，跳过基频估计和自动调教。对存在周期成分的乐器、气声或机械声可另用普通索引与 mixed 模式评测。
- 一条录音包含多段连续音时仍应优先用真实 oto。此处没有从未知长录音自动切分整套 VCV 的能力。

## 元音锚点的数值检验

所有误差以毫秒计。第一列对照只使用波形。日语列可读取文件名或已知音节，不读取内部元音边界。25 ms 以内的计数允许 0.05 ms 的采样时钟取整误差。

| 素材 | 独立计数单位 | 绝对误差中位数，盲 / 日语 | P95，盲 / 日语 | ±25 ms，盲 / 日语 |
| --- | --- | ---: | ---: | ---: |
| Chiaki CV | 113 个不同文件内容 | 15.00 / 5.00 | 85.00 / 32.00 | 86 / 103 |
| NIT SONG070 F001 | 6 首验证曲目中的 618 段 | 5.00 / 5.00 | 70.00 / 40.75 | 527 / 571 |
| つくよみちゃんUTAU音源 | 开发组 8 音区共 200 段 | 4.54 / 3.33 | 23.93 / 14.83 | 190 / 197 |

Chiaki 读取完整文件。其音源设置在规则迭代中做过对照，只算开发材料。别名 お 和 を 对应相同文件内容，去重后有 113 份。日语估计的起点比配置早约 5 ms，结尾中位数晚 80 ms，锚点最差相差 60 ms。结尾刻意多留衰减尾段，不能用来复刻原配置。114 份文件中 13 份提示人工复核。

[另两组](../experiments/loose_timing.py)先用标注截出音节，NIT 两端另补 50 ms 空白。19 首训练歌的时长统计和 6 首验证歌相互分开，验证只计有对应假名的单元音或单辅音接元音。NIT 与つくよみちゃん的平均绝对误差分别由 15.76 降到 11.11、6.94 降到 5.03。分别有 153、67 段变差。歌手和标注标准不同，不能把这些数相加当成独立歌手样本。

## 单音、连续音与宿主对照

Vocal: Chiaki，v1.2，来源与条款见[数据说明](v2-corpus.md)。单音版 114 个 WAV、119 个别名，连续音版 288 个 WAV、839 个别名。均为 44.1 kHz，正常扫描无诊断。同一个歌手的两个版本有相似片段，不能当成两位独立歌手。

在 8,000 步 pilot22_200x64 上用同一个五秒乐句，启用预测音高、五项表情和高频移调。CV、VCV、丢弃配置后的 CV 各自内部有效范围的 ±50 音分命中为 372/372、334/334、358/358。首尾和辅音被剔除，三者的分母因保护区域不同而异。将音高计划整体改高 100 音分，实际中位变化为 100.030、100.015、99.999 音分。预热后重复三次的联通性检查不作性能基准。

[单音实验](../experiments/cv_audit.py)另取上述 113 份中的 5 个元音作模板，排除 ん，剩余 107 个查询。各组命令均为 400 ms，F3、F4、F5。以下三项依次是这三个音高。宿主为本机 [UTvTU Worldline](worldline.md)。比较原波形模板和各自渲染模板两个口径，避免用相同的失真掩盖类别偏移。

| 条件 | 原录音模板命中 /107 | 自身模板命中 /107 | ±50 音分命中 /3,852 |
| --- | ---: | ---: | ---: |
| Worldline 读取配置 | 101 / 101 / 68 | 96 / 101 / 83 | 3852 / 3852 / 3852 |
| UTVocal 读取配置 | 101 / 100 / 67 | 104 / 102 / 82 | 3852 / 3852 / 3852 |
| UTVocal 零散 WAV 日语模式 | 102 / 99 / 67 | 103 / 101 / 82 | 3852 / 3852 / 3852 |
| UTVocal 仅文件名，全段使用 | 102 / 99 / 67 | 103 / 103 / 82 | 3588 / 3661 / 3699 |

原录音之间是 104/107。F5 下 UTVocal 对原录音的 40 个错误全部是 /i/、/u/，其中 /i/ 全被判成 /e/。宿主也有相近的问题。高音的谐波间距增大，固定频带测量受限。不能从这个分数直接推出人能否分辨元音。降八度时部分浮点输出峰值超过 1，导出应给整体增益留余量。

~~~powershell
python experiments/loose_timing.py --panel outputs/v2/anchor/ksnm.json --out outputs/check/timing.json
python experiments/cv_audit.py --bank $bank --sample-index $index --midi 65 --checkpoint outputs/v2/pilot22_200x64/best.pt --device cpu --out outputs/check/cv.json
~~~

第二条要求同一目录有可比对的真实 CV 配置和能逐项对应的文件名。可选 --host 指向受信任的 Windows 版 UTvTU 编译目录，先按宿主说明编译 HostProbe。报告只保留数值，不导出录音。
