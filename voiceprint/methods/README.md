# 声纹识别实验复现

[在线研究报告](https://pwicdsummer.github.io/mako-agent-report/voiceprint/) 研究了两个不同的问题。注册人有没有开口？如果有两个人一起说话，能否只写下注册人的内容？

## 直接复算

解压实验包，在含有 `data/` 和 `methods/` 的目录下运行。只需 Python 3.11 标准库。

```bash
python methods/check.py
python methods/check_improvement.py
python methods/summarize.py data/trials.csv
python methods/summarize.py data/repeat.csv
```

首轮 1,200 条与复测 1,000 条分别保存在 `trials.csv`、`repeat.csv`，汇总为 `summary.json`、`summary2.json`。每行是一次指定目标的测试，两个方向共用一对原始句子。第一轮和第二轮使用同一批 20 位说话人，各轮的 220 条注册及测试录音互不重叠。复测不含合成回复。数据列如下。

| 字段 | 含义 |
|---|---|
| pair、target、other、enrollment | 配对编号、目标句、干扰句、注册句。TTS 表示项目合成回复，文件名不公开 |
| scene | clean 本人独说，plus6、equal、minus6 为目标对干扰的 +6、0、−6 dB，absent 仅旁人，playback 混入等强合成回复 |
| seconds、cosine、chars | 波形时长、与注册模板的余弦相似度、规范化后目标字数 |
| sv_ms、sense_ms、film_ms、attn_ms | 逐条验证、普通转写与两种条件转写的热态毫秒数 |
| *_edits、*_length | 相对目标的字符编辑距离、输出长度。noitn 是关闭逆文本规范化的 SenseVoice 对照 |

A 对应 `gate_sense`，B 对应 `film`，C 对应 `attn`。A 若低于阈值，所有目标字记为删除，输出为空，仅计验证时间。通过时计验证和转写耗时之和。为能离线重算其他门槛，所有信号都另有未经门控的模型输出统计。`gate_film` 和 `gate_attn` 是用同批结果推算的串联方案。P95 取升序第 ⌈0.95n⌉ 个值。没有目标时 CER 无定义，改记非空输出次数。输出一两个字也算一次，未触发真实发送。

## 在 CPU 上体验声纹验证

在独立的 Python 环境中安装兼容的 PyTorch、torchaudio 和以下依赖。第一次运行会从 ModelScope 下载 CAM++ 中文 v1.0.0，默认用随包的三条中文样例演示。已有权重时传入本地快照目录即可离线运行。

```bash
python -m pip install modelscope silero-vad numpy soundfile datasets addict simplejson sortedcontainers yacs
python methods/reproduce.py
python methods/reproduce.py --model ./cam --enroll ./reference.wav --clips ./test-wavs
```

可对照 `data/official-example.json`。请将自备的注册录音与测试文件分开。脚本不打开麦克风、不调用 ASR、不保存模板。每个文件重置 VAD 状态，末尾补至少一秒静音。以 16 kHz 每帧 512 采样点模拟，起始帧到第 95 帧隔 3.008 秒，快检波形包含两端共 3.04 秒。整段验证另计，最短半秒。当前回放口径假定等待窗口一直开启。

## 重新跑中文对照实验

完整模型实验在 Linux、Python 3.11、RTX 5070 Ti 上运行。关键版本见 `environment.txt`。先安装与显卡和本机 PyTorch 兼容的 torchaudio、torchvision。以下命令从公开源取得其余组件，第三方下载依赖各自站点可用性。只需复算表格时无需这些权重和录音。

```bash
python -m pip install funasr modelscope silero-vad numpy soundfile datasets addict simplejson sortedcontainers yacs pyarrow rapidfuzz soxr sentencepiece
python methods/prepare_target_asr.py
python -c "from modelscope import snapshot_download as get; get('damo/speech_campplus_sv_zh-cn_16k-common', revision='v1.0.0', local_dir='cam'); get('iic/SenseVoiceSmall', local_dir='sense')"
curl -fL --retry 3 -o aishell.parquet https://huggingface.co/datasets/OmniEvalKit/omnievalkit-dataset/resolve/main/aishell1_test/test-00000-of-00001.parquet
python methods/compare_runtime.py --modelscope cam/examples
python methods/evaluate.py aishell.parquet cam sense methods
python methods/evaluate.py aishell.parquet cam sense methods --repeat
python methods/summarize.py trials.csv
python methods/summarize.py repeat.csv
python methods/verification.py aishell.parquet cam .
```

`prepare_target_asr.py` 固定 [研究代码](https://github.com/YuCeong-May/Unified-TS-ASR) 提交和[两套权重](https://huggingface.co/YuCeong-May/Unified-TS-ASR)的 SHA-256。推理适配器只引用研究仓库新增的模型类，不更换项目内的 FunASR。B 为 speaker-cue-ts-asr-embedding，C 为 speaker-cue-ts-asr-embedding-free。两者都用贪心 CTC 解码，不使用文字线索。核验脚本在两条官方样例和它们的混音上与上游推理对照，并逐张量核对 B 和 A 的 CAM++。这不是对论文整套测试协议的重现。

数据取自 [AISHELL-1 测试集](https://openslr.org/33/) 的 [OmniEvalKit 镜像](https://huggingface.co/datasets/OmniEvalKit/omnievalkit-dataset/tree/main/aishell1_test)。以固定种子 20261216，从每人的 3–6 秒纯汉字标注语音中单独抽注册句和 10 条测试句，注册只取前 5 秒。每轮重新打乱说话人并两两配对。将两条音轨起点对齐，末尾补零至相同长度，调节能量比并将总峰值归一到 0.9。整段能量包含静音。两次指定目标使用完全相同的等强混音。强弱对照中，相同波形换人后信干比变号。注册特征预先缓存，随机打乱任务，前 12 组做预热，随后对完整列表逐条执行。每种方法执行前后都同步 GPU。软件栈、缓存和硬件负载都会影响耗时。

如需核验第 18 对，给首轮命令添加 `--debug public-decodes.json`，筛选 pair 为 18、scene 为 equal 的行。该选项只留存公开语料的转写，默认不生成逐句文本。验证实验 `verification.py` 在单人语音上把每个测试句与 20 份模板比较，误接率和误拒率的平均值最小者入选。如有并列取较低阈值。首轮选出的阈值原样用于复测，两个分母分别是 3,800 和 200。所有对照都复用了说话人，不能把每行当作完全独立的受试者。

## 复现改进方案

主文中图 3、4 与表 1 的数据见 [干扰实验](../data/interference.csv)，运行 `python methods/compare_interference.py` 即可核对。选人实验和绘图步骤见[文末说明](#补充对照与图-15)。

核对改进方案时可查看 [确认轮逐条数据](../data/confirm.csv)。第 04 节附表的各项对照都使用相同的输入。用以下命令可以从 CSV 检查分组、放行规则、汇总值和配对检验，无需显卡。

```bash
python methods/check_improvement.py
python methods/stats_new.py data/confirm.csv
python methods/paired.py data/confirm.csv --candidate f
python methods/graphs.py data/confirm.csv
```

### 各条路径

| CSV 前缀 | 实际执行顺序 |
|---|---|
| a 原系统 | CAM++ 余弦 ≥ 0.30 时将原音交给 SenseVoiceSmall |
| b 目标转写 | 用注册声纹调制 Unified-TS-ASR 的 E1 模型 |
| g 先验后写 | 余弦 ≥ 0.30 时才执行 b |
| d 只看识别器 | 从 b 的同一次前向计算中提取特征，判断本人是否开口 |
| e 融合判定 | 合并 d 的分数与两种声纹相似度，再按开发集阈值判断 |
| f 分离复核 | 融合分数落在中间区域时分离两路，分别验证身份 |

先前的 A、B 模型沿用原设置，重新抽取每人 5 秒注册音。前缀加 `_ms`、`_edits`、`_length` 分别指实测毫秒、编辑数和规范化输出字数。缺席时编辑数等于输出字数。短片段没有逐字标注，只计非空输出，编辑数留空。每条任务打乱方法顺序，预热 16 组后逐一计时，CUDA 前后同步，不同路径不共享测试时的模型输出。注册特征缓存。不计 VAD、采集、网络与生成回复。

- `heldout.csv` 为探索轮，含 a、b、g、d。观察到 d 对双旁人混音误判较多后，补做融合判定并设计了复核路径。探索轮用于设计，不作为最终的独立检验。
- `confirm.csv` 为固定规则后的新录音，含全部六种方法。target 为指定说话人，trial 从 0 到 19，enrollment 为注册语音，first 和 second 为参与测试的两路原音。只有旁人时，指定的说话人没有发声。double 为两名旁人的 0 dB 混音，short 和 short_absent 分别截取本人或旁人录音中心 1.5 秒。playback 为中文目标句加等强项目合成回复。
- `cosine` 为 CAM++ 整段余弦，`presence_score` 为 d 分数，`combined` 为融合分数，均非概率。f_route 取 empty（候选为空）、reject（低于 −2.5）、accept（至少 3.0）或 separate。复核取两路与注册模板余弦的最大值 f_peak，至少 0.58 时保留 b 的原候选。分离结果仅用于身份核对。0.58 沿用先前单人实验的阈值，分流上下界参考探索轮分布选定，未用确认轮调参。
- 汇总在 `heldout-summary.json`、`confirm-summary.json`。每人指标及分流数在 `routes.json`。附加统计 `paired.json` 中的差值为 f 减对照，单位为百分点。每个注册人内部配对，保留全部任务。每次抽样按抽到的总字数或任务数重新加权，20,000 次有放回抽人，取 2.5% 和 97.5% 分位数。区间逐项给出。另按人整组交换两种方法，枚举 1,024 种符号组合进行双侧检验。三项指标乘两个对照的六个 p 值一起做 Holm 校正。只有 10 人，各组复用了干扰者，组间独立性有限。不能据此保证新说话人、设备或真实房间的效果。

### 训练和实跑

按上节取得原模型和语料。另装以下依赖，下载 [MossFormer2 的 16 kHz 双人分离模型](https://huggingface.co/alibabasglab/MossFormer2_SS_16K)。`prepare_separator.py` 固定 [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) 代码及权重版本，并逐文件校验哈希。复核使用支持 BF16 的 CUDA 显卡，单次输入一整句短音频。

```bash
python -m pip install scikit-learn==1.9.1 einops==0.8.1 rotary-embedding-torch==0.8.9 torchinfo==1.8.0
python methods/prepare_separator.py
python methods/selective_input.py cam reference.wav test.wav
python methods/evaluate_presence.py aishell.parquet cam sense methods data data/presence.json --output exploratory.csv
python methods/evaluate_presence.py aishell.parquet cam sense methods data data/presence.json --dual data/dual.json --confirm --separator methods --output confirmation.csv
python methods/stats_new.py confirmation.csv
python methods/paired.py confirmation.csv --candidate f
```

不提供 `--tts` 时每轮 1,600 条公开任务。两轮都加上 `--tts replies` 可再测试 200 个等强系统回复混音。两轮复用这 200 条回复，目标句和注册音均更换。样本与场景间存在重复，不能把同一片段衍生的多个混音当成多个独立的人。

为便于重训，`next_data.py` 固定说话人名单和抽样种子。用 AISHELL-1 官方测试划分做课程内部再划分，结果不能与官方榜单比较。排除旧实验已出现的 440 条原音。从其中 10 位说话人抽取每人 1 条注册音和 3 组各 40 条原音，构成 3,200 个训练任务。剩下 10 人每轮分别取 1 条注册和 3 组各 20 条原音，组成目标句、旁人一、旁人二三组。每轮使用 610 条公开原音，两轮互不重叠。仅针对本次训练的两个分类器保证拟合与评测说话人分离，外部预训练模型的完整语料未知。

```bash
python methods/train_presence.py aishell.parquet methods data --out presence-local.json
python methods/dual.py aishell.parquet data cam methods dual-local.json
```

冻结原模型。分类器 d 读取末层编码器 256 维时间均值、256 维标准差和 16 个 CTC 统计量，用标准化、类别平衡的逻辑回归预测本人是否发声。按 trial 模 5 在训练部分交叉拟合，同一原音的各种变体在同一折。d 的开发阈值使漏检率与误检率之和最低。e 输入是裁剪到 [−6, 6] 的 d 折外分数、原始余弦和去掉训练集本人独说均值后重新归一化的余弦。开发阶段按漏检率加两倍误检率选择 e 的阈值。权重二是对常开麦克风干扰成本的主观设定。开发折用于选参数，不能替代确认轮。公开参数仅取自公开语料，未用任何项目个人语音拟合。

用本地录音复测第 05 节的 100 组混音，可运行下列命令。输出见 `field-eval.json`，只记录每种方法相对自身单独输入时的稳定性。五段本人音频各复用 20 次，干净输出为空时不算一致。edit_ratio 为编辑总数除以相应非空干净输出的总字数，不代表相对人工真值的 CER。

```bash
python methods/field_eval.py cam sense methods data/presence.json data/dual.json methods reference.wav replies
```

## 项目记录与可复现边界

- `data/field-summary.json` 记录了 2026 年 4 月 28 日至 12 月 16 日、164 个有记录日期的 5,926 条对话。5 月 6 日的两组窗口来自本人事后纠正，横轴是写入时间。没有完备的输入渠道与漏句标注。
- 桌面代码为 `core/voice_listener.py` 中的 `_audio_callback`、`_quick_voicelock_check`、`_voicelock_filter`、`_transcribe_with_voicelock`。从当前目录运行 `python methods/replay_desktop.py /path/to/project` 需要该工程及其本地缓存。模板缺失与模板可用两个监听器共享分段结果，转写调用用计数器记录。独立脚本 `reproduce.py` 在同批文件上的分段、分箱和统计与实际回调一致。汇总见 `data/desktop-summary.json`。
- 10 月 12 日桌面日志与 `verify_asr_warmup_20261012.py` 记录同一 5 秒样本的首次与再次 ASR 分别为 10,165.58 和 19.80 ms，预热完成后验证加转写为 37 ms。总预热 17.491 s，样本来自注册录音，仅用于测耗时。
- `python methods/playback.py cam reference.wav replies` 用一条至少 30 秒的单声道 16 kHz 录音做同场压力测试，前 5 秒提取临时模板，之后 25 秒分成 5 条。首轮从 375 条至少 5 秒的回复中固定抽 100 条，每条取前 5 秒，循环配对。见 `data/playback.json`。
- `evaluate.py` 不加 `--tts` 时首轮只跑 1,000 项公开语料任务。另加 `--tts replies` 可用自己的 200 条以上 3–6 秒 WAV 做附加实验。正式首轮从 301 条符合时长的项目合成回复中抽取 200 条，加入公开测试句。私有音频、原始聊天、注册向量与完整工程均不随包发布，相关实验只能复算已公布的统计或用自己的数据重跑。未用真实设备或房间回声做等效性假设。

论文与代码见 [CAM++](https://arxiv.org/abs/2303.00332)、[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)、[Unified Target-Speaker ASR](https://arxiv.org/abs/2609.33853)。试听音频的来源、加工方式与 Apache 2.0 许可见站点的 [NOTICE](https://pwicdsummer.github.io/mako-agent-report/voiceprint/assets/NOTICE.txt)。

## 第 05 节 · 分离后选人，再转写

这条路径直接保留项目的 SenseVoiceSmall。全段单通道混音经双人分离后，对两轨分别计算 CAM++ 余弦，取分数更高的那条作为候选。分数不足 0.58 就返回空串。在第 04 节的按需复核中，分离结果只用于身份验证。这里识别器接收分离后的音频。分离和判断不使用原始独立音轨。运行以下命令需要按前文准备好 CAM++、SenseVoiceSmall、MossFormer2 及软件环境。TDANet 用于第二条命令和项目回放比较。

```bash
python methods/prepare_tda.py
python methods/extract_input.py cam sense reference.wav test.wav --model tda
python methods/extract_input.py cam sense reference.wav test.wav --model moss
mkdir -p listening
python methods/listen_tracks.py aishell.parquet cam sense methods listening
python methods/evaluate_tracks.py aishell.parquet cam sense methods data --output tracks.csv
python methods/stats_new.py tracks.csv
python methods/field_tracks.py cam sense methods reference.wav replies
python methods/field_tracks.py cam sense methods reference.wav replies --repeat
```

- `listen_tracks.py` 使用第 02 节第 18 组的公开原始浮点混音，不接受项目语音。试听结果对应 `data/listen.json` 和 `assets/track-a.wav`、`assets/track-b.wav`。网页端不上传或采集声音。
- `evaluate_tracks.py` 复用第 04 节确认轮的波形，属于观察主结果后追加的描述性对照。提供 `--tts replies` 时再加入 200 个等强回复混音。a 重新运行现有系统，h 表示 MossFormer2 分离、选人后转写，h_peak 为两路中较高的余弦分数。随机打乱次序，同一轮的 a、h 每次调用前都固定随机种子。考虑到重新运行与解码的细小波动，以 `tracks.csv` 中同轮的 a 为准。该组数据不进入六项假设检验。
- `field_tracks.py` 首批选样与 `field_eval.py` 相同。第二批从时长超过 6 秒、且未参与首批的文件中另抽 100 个。两批固定同一位本人的 5 段，每段各配 20 条回复。首批只在进程开始固定种子，原系统单听本人时重复调用也出现 1 句变化。为控制这种波动，第二批每次调用前都用 20261217 固定种子。两批中的混音均以当轮原系统单听本人时的转写为共同参考。它与第 04 节按每个模型自己的干净转写计算的一致性分母不同。两批汇总分别为 `data/field-tracks.json` 和 `data/field-repeat.json`。
- 每次先用 [MossFormer2](https://arxiv.org/abs/2312.11825)（BF16）或 [TDANetBest](https://huggingface.co/JusperLee/TDANetBest-2ms-LRS2)（FP32）分离，再用相同的 CAM++ 和识别器。每一路恢复至混音的均方根幅度。按 [SI-SDR](https://arxiv.org/abs/1811.02508) 比较选中的候选波形和已知干净原音，包括未通过阈值的样本。相同波形在不同软件版本、随机种子和硬件下可能有细微数值差异。
- 所有本地混音实验只输出分组统计。未公开个人音轨、项目回复、原始文字或注册向量。在用的桌面监听器没有改动。

## 补充对照与图 1–5

以下命令仍从含 `methods/`、`data/` 和 `assets/` 的目录执行。两项对照均使用公开的 AISHELL-1 录音，无需个人录音或项目合成回复。

### 同一混音更换注册人

首轮与复测各核对 1,000 条公开任务。每轮 100 对原音，每对生成 1 段等强混音和 2 段相差 6 dB 的混音，两人轮流作为目标。同一波形分别推理两次，得到每轮 300 行配对结果。等强时 L、R 按测试句编号排序，相差 6 dB 时 L 为较响者。两份输出逐字比较前经过 `evaluate.text` 规范化。按未除以句长的编辑距离判断更接近哪份原文，平局和空输出单列。只有相对指定原文零编辑才算整句正确。

用 Python 标准库即可从配对表复算汇总。首轮另有 200 条合成回复任务，配对时已排除。

```bash
python - <<'PY'
import csv, json
from methods.switch_analysis import summary
for name, skipped in [('switch', 200), ('switch-repeat', 0)]:
    with open(f'data/{name}-pairs.csv') as f:
        rows = [{k: v if k == 'case' else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert len(rows) == 300 and summary(rows, skipped) == json.load(open(f'data/{name}-summary.json'))
    print(name, 'OK')
PY
```

原始任务表只记录长度和编辑数，无法据此判断两份文字是否相同。要重新逐字核验，按前文准备模型，用同一次运行的 `--debug` 文本和 CSV 生成配对表。以下命令不加载合成回复，首轮 `excluded_playback` 也为 0。

```bash
python methods/evaluate.py aishell.parquet cam sense methods --debug public-decodes.json
python methods/switch_analysis.py public-decodes.json trials.csv --prefix rerun/switch
python methods/evaluate.py aishell.parquet cam sense methods --repeat --debug repeat-decodes.json
python methods/switch_analysis.py repeat-decodes.json repeat.csv --prefix rerun/switch-repeat
```

### 旁人语音与匹配噪声

`interference.py` 复用确认轮的 10 人，每人 20 组。每组保留本人独说、仅一名旁人、仅两名旁人三种条件，再将同一目标句分别与旁人语音和匹配噪声按 +6、0、−6 dB 混合，共 9 种条件、1,800 次任务。噪声由同一旁人录音随机化傅里叶相位生成，保留整段幅度谱、时长和能量。每组三档强度复用同一噪声。这个对照同时改变了声音的时间结构，无法单独估计语义的影响。

五种方法在同一批输入上重新运行。依次用 `raw`、`a`、`b`、`f`、`h` 表示仅用 SenseVoiceSmall、原系统、声纹引导、按需复核和先分离再选人。仅旁人发声时统计非空输出次数。其余条件按总参考字数计算 CER，按注册人整组有放回重抽 20,000 次，报告每种方法各自的 95% 分位数区间。f_minus_a 表示按需复核减原系统的字错率差（百分点），按未取整的总编辑数计算。每次按人配对重抽样，取差值分布的 2.5% 和 97.5% 分位数。lower 记录错误数下降的人数，rejected_at_review 记录进入分离复核后被拒绝的句数。这项追加对照不计入前述六项检验。

第一组命令用标准库核对任务编号、原音配对和输出规则，复算包内汇总。第二组命令使用前文的 CUDA 环境和 MossFormer2 重新推理。`next_data.generate` 从包内 `trials.csv`、`repeat.csv` 和 `heldout.csv` 读取公开录音编号，排除早期轮次的原音。`confirm.csv` 供复算时核对配对关系。

```bash
python methods/compare_interference.py data > interference-check.json
python -c "import json; assert json.load(open('interference-check.json')) == json.load(open('data/interference-summary.json'))"

mkdir -p rerun
cp data/confirm.csv rerun/
python methods/interference.py aishell.parquet cam sense methods methods data --out rerun/interference.csv
python methods/compare_interference.py rerun > rerun/interference-summary.json
```

### 从公开结果绘图

绘图无需显卡。图 2 读取首轮 `data/switch-summary.json`，图 3、4 使用 `data/interference-summary.json`，图 5 使用 `assets/` 中的 `mix.wav`、`track-a.wav` 和 `track-b.wav`。本次绘图环境为 Python 3.12.14，依赖版本如下。中文使用 [Google Fonts 的 Noto Sans SC 可变字体](https://github.com/google/fonts/tree/main/ofl/notosanssc)，按 [SIL OFL 1.1](../assets/NotoSansSC-LICENSE.txt) 授权。脚本生成 440 和 650 两种字重。

```bash
python3.12 -m venv tmp/sv-paper/.venv
PLOT=tmp/sv-paper/.venv/bin/python
"$PLOT" -m pip install matplotlib==3.11.2 numpy==2.6.0 scipy==1.18.1 fonttools==4.69.1
curl -fL --retry 3 -o tmp/sv-paper/NotoSansSC.ttf 'https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf'
"$PLOT" methods/figure_fonts.py tmp/sv-paper/NotoSansSC.ttf tmp/sv-paper/fonts
"$PLOT" methods/paper_figures.py tmp/sv-paper/fonts
```

默认将图 1–5 的 PDF 和 SVG 写入 `figures/`。可用 `--only 25` 单独重绘图 2 和图 5，用 `--preview tmp/sv-paper/preview` 另存 PNG 预览。
