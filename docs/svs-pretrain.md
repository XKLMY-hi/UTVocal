# 首次歌声联合预训练

这条路径从零训练两个模型。训练可以分开跑，导出后共用一套乐谱、音色和手改音高协议。V2 编解码器已有的 96,000 步仅用于对照，既不初始化这两个模型，也不参与新模型的推理。当前目标是确认值得继续的训练方向。未验证整体听感超过 UTAU。

## 输入和输出

1. 导入日语 CV、VCV 或有标注的零散采样时，提取五个元音的静态音色差异，按音区投票，用训练人群的谐波观测模型校正，再保存 5×32 个数。可另外保存起音、相对音高习惯。只有短元音时不推断持续颤音。保存的个人参数留在使用者设备上。
2. 输入 UST 音符和歌词。起音模型根据相邻音、辅音和时值预测辅音及韵腹起点。一个只读相对音程特征的神经网络补充谱面曲线，按 5 ms 网格导出相对 A4 的绝对音分。编辑器回传完整曲线后不再运行音高模型。
3. [乐谱网络](../utvocal/svs/score_model.py)读取符号、相对位置、谱面音区和静态音色。主干输出 50 维声学修正量，另外预测条件残差流。默认使用确定性的中心预测，保留谱面音区对发声的影响。实验选项 `--variation` 启用可复现的变化。它的作用和建议强度需要在训练后检查。
4. [波形网络](../utvocal/svs/wave.py)从 53 维显式控制和最终音高直接生成 48 kHz 波形。周期激励、白噪声分别经过预测的滤波器，周期成分带最小相位先验与有界残差。合成不输入目标录音、参考相位、片段残差或旧模型生成的波形。训练包括三种尺度的频谱损失、五个周期和三个短时傅里叶判别器以及特征匹配。
5. 张力改变高次谐波和起音冲劲，力度偏向整体增益，声带紧张度改变前两次谐波比例，另有性别和气声。它们是显式声学控制，尚未验证在听觉上互相独立。旧的唱法提示可外接，但这次预训练不直接监督怒音和假声。没有明确基频的无生物声源保留 V2 材质模式。

## 数据和隔离

详见[来源、作者、标注、许可及处理记录](../recipes/svs_sources.json)。所有训练和验证录音共 12,037 条，17.343 小时。训练 15.160 小时，验证 2.184 小时，测试素材未打包。声库导入与模型训练严格分开。

| 来源 | 训练条数 | 验证条数 | 训练时长 | 用途 |
| --- | ---: | ---: | ---: | --- |
| [NIT SONG070 F001](https://hts.sp.nitech.ac.jp/archives/2.3/HTS-demo_NIT-SONG070-F001.tar.bz2) | 19 | 6 | 18.27 分钟 | 训练曲全有谱面 |
| [PJS v1.1](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) 与 [v2 手工标注](https://github.com/UtaUtaUtau/pjs-manual-labels/tree/022d09bffeda9ca122d59a9e5ebfcedd98f5709a) | 70 | 15 | 18.99 分钟 | 训练中 68 首可对齐歌词和独立乐谱，另两首仅音素和波形 |
| [VocalSet 1.1](https://zenodo.org/records/1442513) | 2,313 | 365 | 5.466 小时 | 训练与验证歌手分离，选取琶音作为音色参考，另用音阶练习监督稳定元音 |
| [Lem Singing Corpus](https://huggingface.co/datasets/wik-wav/lem-singing-corpus/tree/b0abb62885d662d718af017afff75cea94f4fff8) 日语 | 1,441 | 231 | 1.535 小时 | 录音表和对齐音素，三种声色合计一位来源 |
| 同一录音表的英语部分 | 6,355 | 798 | 7.062 小时 | 仅作波形训练，不提供语言和乐谱监督 |
| [Lux](https://huggingface.co/datasets/Lami/Lux-Japanese-Speech-Corpus) | 424 | 0 | 0.476 小时 | 少量朗读，仅作波形训练 |

能直接监督日语谱面演唱的只有 **两位歌手、87 首、36.78 分钟**，验证为 19 首、9.66 分钟。限制风格泛化和唱法联想。波形训练的声源抽样权重为 VocalSet 44%，NIT、PJS、日语录音表各 13%，英语录音表 9%，Lux 8%。同来源歌手等权，再按可用裁剪数量的平方根抽样。长录音表不会占去一半的训练步。

- NIT 和 PJS 延续既有按曲分组。VocalSet 训练 13 位，验证 2 位，其余 5 位不读入本轮。Lem 按语言及原始录音表条目分组，不允许同一行不同声色或音区跨分区，排除原有交叉音高面板涉及的十个日语条目共 240 条录音。
- 音色人群统计量、音素均值和发音时序仅用训练分区。日语参考按录音组四折交叉取样。验证曲只使用训练曲作参考。保留歌手的琶音与目标音阶互斥。谱面、真实音素时钟、稳定元音三类监督分别记录。只有独立乐谱训练相对音高。验证集用于选模，不能当作最终盲测。
- 统一单声道 48 kHz、限制增益、5 ms 分析帧和标签转换。训练前比对源录音、分区、标注、大小和文件指纹。不同平台从原始数据重建时，允许浮点分析的末位变化。恢复训练必须使用完全相同的缓存。
- 输入中含 CC BY-SA 4.0 的 PJS 及其标注。保留作者和改动信息，代码、语料、权重以及角色授权分别管理。此处只做私有研究验证，没有作出可商业分发权重的结论。个人声库、角色、非商业评测资料与 UTAU 二进制均不进入训练包。

## 复现与迁移

使用 Python 3.12，先按显卡环境安装 PyTorch，再按 `requirements.txt` 安装依赖。设置 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 和 `OPENBLAS_NUM_THREADS=1`，避免小矩阵多线程争用。下面的命令从项目根目录或已验证的代码包根目录运行。每轮使用新输出目录。

### 离线检查和数据准备

~~~sh
python -m unittest discover -s tests -p 'test_svs*.py'
python -m utvocal.svs rehearse --out runs/procedure --device cpu --micro 1
python -m utvocal.svs preflight --device cuda --precision auto
~~~

第一种预演自动生成小型程序信号，在两个阶段分别保存并重新加载断点，导出独立推理包，渲染 5 秒谱面并检查音高修改和五项表情。加 `--full-size` 可先在不传任何录音时测目标尺寸。任何一次 `rehearse` 都只做短程检查。

原料按上方链接取得指定版本，保持原名。VocalSet、Lux 和 NIT 可使用 `experiments/fetch_corpus.py`。将 PJS 的 `PJS_corpus_ver1.1.zip` 和 `manual-022d09bffeda9ca122d59a9e5ebfcedd98f5709a.zip` 放到 `data/raw/pjs`，将 Lem 的原始 `train.parquet` 放到 `data/raw/lem`。只有从原料准备时需要 PyArrow，本地使用 20.0.0。

~~~sh
python experiments/prepare_svs.py --raw data/raw --out data/svs-A --workers 2
python -m utvocal.svs preflight --device cpu --data data/svs-A
~~~

有既有已核验的 V2.1 波形与特征缓存时，首条命令可追加 `--base data/v22_corpus --features data/v23_features`，只读取 VocalSet 和 Lux 的训练与验证记录。NIT 与 PJS 按歌曲重新构建。

### 单卡试跑

[代码打包器](../experiments/bundle_pretrain.py)只读取指定 Git 提交中列出的源码、测试、谱例、配置和本文。构建输出与代码目录分开。校验整个 ZIP 的 SHA-256 后再解压，代码包不含语料和任何私人参数。

~~~sh
python experiments/bundle_pretrain.py build --profile svs outputs/svs-kit.zip
python experiments/bundle_pretrain.py verify outputs/svs-kit.zip --extract outputs/svs-kit
~~~

只有在授权的私有环境中才传数据。预处理缓存包括实际录音的浮点 PCM，视作原始音频管理。只需 `audio.f32`、`controls.f32`、`manifest.json` 三个文件，共 14,640,354,619 字节。不要同步整个工作区或 `data/`。本机此份清单 SHA-256 为 `adbf9cfdff0da1de4fd5fc2534f2fcf5f767dc37ad93e62198a376d04af443f4`，另两个文件的 SHA-256 写在清单内。

可用单张 [Tesla V100 16 GB 或 32 GB](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf) 试跑。建议 32 GB 主存，存放处理后数据、环境和断点的持久磁盘至少预留 50 GB。需从原始素材重建时另计下载空间。正式批量 16 不变，显存受限时用 `--micro 4` 或 `--micro 2` 累积梯度。

[Volta 的计算能力为 7.0，最后支持的工具包为 CUDA 12.x](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)。建议选择[官方 PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/) 的 cu118 或 cu126 构建，先测试卷积、FFT 与反向传播。V100 不具备[原生 BF16](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/05-appendices/mathematical-functions.html)，`auto` 会使用 FP32。在原生支持的卡上仅将部分网络切换到 BF16，FFT、激励和频谱目标保持 FP32 或更高精度。实际步速和显存以各台机器的短程测试为准。

~~~sh
python -m utvocal.svs preflight --device cuda --precision auto
python -m utvocal.svs rehearse --out runs/trial --device cuda --precision auto --full-size --micro 4 --data data/svs-A
~~~

检查 `runs/trial/check.json`。两个阶段各 12 步，第 6 步存停并恢复。判别器提前到第 5 步加入。与正式训练使用相同宽度、深度、有效批量和裁剪时长，预热、判别器介入、验证面板和训练长度不同。记录的时间外推只用最后一个区间，不含定期验证、文件写入、传输或重启。新设备的首轮应按实测速率重新估算。

已有 PyTorch 2.3.0+cu121 的 V100 镜像也可以先检测。该版本没有新版原生 BF16 查询开关，训练器先检查计算能力。更换软件版本应重新开始预演，已有断点需沿用原环境。

V100 上预演时另测了 [PyTorch 的 cuDNN v7 兼容开关](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)。启动进程前设置 `TORCH_CUDNN_V8_API_DISABLED=1` 后，本机远程实例在微批量 16 下的波形训练峰值显存从约 12,282 MiB 降至 2,744 MiB，预热后均值从 0.457 降至 0.243 秒/步。以上是程序信号的四步热样本。不同机器要重新测量。断点会绑定该开关。

显式选择 `--precision fp16` 可试用半精度的时序网络和判别器。损失缩放器先对生成器和判别器的全部梯度反缩放并检查，任何一方溢出都不更新，降低缩放率后用相同随机数重做该步。保存断点时保留缩放状态。只有自动模式会按是否支持原生 BF16 选择精度。

### 有上限的首轮训练

先检查 3,000 步波形和 1,000 步乐谱。预设全程上限为 120,000 步波形与 18,000 步乐谱。短程试训也用正式学习率计划。两阶段可以任意顺序运行。`score` 单独训练只读取已核验的清单和控制帧，允许在 PCM 文件仍在传输时启动。`wave`、`preflight --data` 和完整预演始终核验全部文件。

~~~sh
python -m utvocal.svs train wave --recipe recipes/svs_pretrain.json --data data/svs-A --out runs/first/wave --device cuda --precision auto --micro 4 --stop-after 3000
python -m utvocal.svs train score --recipe recipes/svs_pretrain.json --data data/svs-A --out runs/first/score --device cuda --precision auto --micro 4 --stop-after 1000
python -m utvocal.svs export --wave runs/first/wave --score runs/first/score --out runs/pair-3000-1000
python -m utvocal.svs check --model runs/pair-3000-1000 --device cuda --rounds 20 --out runs/check-3000-1000.json
~~~

每个输出目录只用一个写进程。断点 `resume.pt` 包含当前训练权重、指数移动平均、判别器、优化器、验证历史、未完成验证区间和验证集最优的推理参数。保存使用临时文件和原子替换。续训时重复同一训练命令，加 `--resume` 并把 `--stop-after` 调高为下一绝对步数。训练代码、机器和软件信息、输入清单、配方、精度和微批量需匹配。建议在阶段停点备份断点和报告。不要从短预演断点接续正式配方。

仅导出经过验证的两组 EMA 参数。以 `model.json` 校验 `networks.pt`、`field.json` 的配对关系。推理端无需训练集、判别器或优化器。整套模型只载入可信来源。

## 本地合成和对照

将导出的模型放入 `models/pair`。以下示例在本地导入一个具备 `_G4` 层的个人声库，也可用 `--note` 或 `--register-suffix`。不指定音色时使用人群均值。声库路径只出现在导入阶段。预览和合成使用同一导出版本。

~~~sh
python -m utvocal joint-profile my-bank local/voice.json --field models/pair/field.json --suffix _G4
python -m utvocal pitch-profile my-bank local/style.json --suffix _G4
python -m utvocal.svs plan examples/sora.ust local/pitch.json --model models/pair --pitch-profile local/style.json
python -m utvocal.svs render examples/sora.ust local/song.wav --model models/pair --profile local/voice.json --pitch local/pitch.json --expressions examples/sora.expression.json --device cuda
python -m utvocal.svs check --model models/pair --profile local/voice.json --device cpu --threads 2
~~~

编辑 `cents_from_A4` 即可替换预览。曲线采样点从 `(i+0.5)×240−lead` 开始计算，单位为 48 kHz 下的采样。谱面首音前的辅音可能产生前导，导出的文件含前导。默认 WAV 只在样本峰值超过 −1 dBFS 时整句衰减。计时和声学指标使用增益调整前的浮点信号。编辑器常驻进程可用 `python -m utvocal.worker --svs-model models/pair --profile local/voice.json --device cuda`。一个进程可预载多个个人参数。请求仍走已有预览、渲染、取消和修订号协议。

### 短训后如何决策

1. 先看两条验证曲线。波形模型在真实分析条件下检查分来源的频谱距离、能量和过载。乐谱模型只从谱面与独立音色预测，分别汇报静态模板基线、元音误差和有监督帧的音高误差。流残差默认关闭。音高头的验证误差在平滑与宿主编辑前测量，不能替代波形音准检查。
2. 同一首歌、同一个音色、固定种子，检查手动升调、音高以外的控制参数、五项表情、非零前导与 44.1 kHz 宿主换算。5 秒乐句的预热后 P95 目标为 2 秒，分开记录加载、第一次推理、预览及整句用时。
3. 只在本地复用原始 UTAU 对照。比较已知音高下的元音谱差、五选一、同音高换声、短时动态和未检出占比。另用独立乐谱验证自动调教。不能把提供真人音高后的效果归功于预测器。按歌曲和歌手报告，不把重叠窗、不同随机种子算成新歌手。
4. 若波形验证下降而纯乐谱结果长时间没有改善，先检查音素、时序、声学预测与训练覆盖。若同库与无参考几乎相同，优先检查音色条件。出现非有限数值、明显失声或跨分区污染应暂停。通过这些检查后才扩大预算，最终以相同输入、等响、随机顺序的人耳比较评估听感。
