# VoxCPM2 声音克隆调优

本机工程位于 `E:\VoxCPM2调优`。模型、可编辑的 VoxCPM 源码、推理配置和实验脚本都在这里。运行时使用 Ubuntu-24.04 内专用的 Python 3.12 环境，不需要启动云兜、Windows Conda 或其他机器人项目。

[打开已生成的 12 条样音对照](outputs/20261217-141356-compare-ac09/试听对照.html) · [迁移验收](docs/验收记录.md) · [修复与回归](docs/修复与回归.md) · [查看模型文件清单](docs/voxcpm2-model-manifest.json)

## 立即开始

双击 [工作台.cmd](工作台.cmd) 打开本机声音实验室，也可执行 `.\lab.cmd studio --open`。工作台仅监听 [127.0.0.1:18193](http://127.0.0.1:18193)，按 Ctrl+C 关闭。在“样音对照”选文本和轮次，用空格播放、A/B 同步切换，点击波形定位。盲听会随机排序并隐藏参数。自然度 1 至 5 分保存在当前浏览器，退出盲听后可导出。自动指标与人工评分分开显示。

“新建实验”支持内置合成参考的参数搜索、勾选授权后加载已回读的 LoRA 和从 `data/` 清单启动训练。“训练监控”显示损失、进度、数据摘要和适配器回读状态。工作台使用与命令行相同的 GPU 锁，仅供可信本机用户使用。关闭页面不会取消已提交的任务。请在退出服务前等待任务完成。详见[架构升级与回归](docs/架构升级与回归.md)。

在 Windows PowerShell 中运行。已安装的这台电脑可以直接用。

```powershell
Set-Location -LiteralPath 'E:\VoxCPM2调优'
.\lab.cmd synth --text "春天到了，我们去河边散步吧。"
.\lab.cmd compare --include-text
```

第一条实验使用项目合成的中性参考音色，生成 `speech.wav`。第二条使用 [compare.json](configs/compare.json) 跑中文和中英混读。每次实验都会打印新的 `outputs\日期时间-任务-编号` 目录。打开其中的 `试听对照.html`，可以切换同一秒的音频、隐藏参数盲听、标记偏好并导出 JSON。试听页和同目录 WAV 要一起保留。每次加载都校验模型，首次运行还要初始化 GPU，请等待控制台进度。

| 要做的事 | 命令 |
| --- | --- |
| 核对模型、依赖、源码来源和 CUDA | `.\lab.cmd doctor` |
| 查看原生与流式的能力、实际配置和版本摘要 | `.\lab.cmd capabilities` |
| 启动本机流式网关，接受请求前预热一次 | `.\lab.cmd serve` |
| 搜索 CFG、步数和参考模式并离线评估 | `.\lab.cmd tune --config configs/tune.json --evaluate` |
| 对照逐段上传和请求内复用 | `.\lab.cmd benchmark --repeat 2 --evaluate` |
| 调整 CFG 强度、扩散步数和种子 | `.\lab.cmd synth --cfg 1.6 --steps 10 --seed 42` |
| 对照三种克隆模式 | `.\lab.cmd compare --config configs/modes.json --include-text` |
| 从一次合成参考检查 LoRA 更新、保存和回载 | `.\lab.cmd lora-smoke` |
| 验收本机流式克隆，自动管理推理进程 | `.\lab.cmd smoke` |
| 离线测试，无需启动推理 | `.\lab.cmd test` |

也可在 WSL 项目根目录用 `bash lab.sh` 代替 `.\lab.cmd`。相对路径均从项目根目录解析。Windows 路径带空格时加引号。

## 用自己的授权音频

只处理已获说话人知情同意的录音。将参考录音、逐字原文和目标文字分别放到本地的 `data` 目录，文本用 UTF-8。直接使用 `--ref-text` 或 `--text` 的内容可能进入终端历史，私密内容优先用文件参数。

```powershell
.\lab.cmd synth --ref data/ref.wav --ref-text-file data/ref.txt --consent --text-file data/target.txt
.\lab.cmd compare --ref data/ref.wav --ref-text-file data/ref.txt --consent --config configs/compare.json
```

- 输入支持 WAV、FLAC、M4A、MP3、WebM 和 OGG，2–30 秒、最多 20 MiB。参考音频归一化为 24 kHz 单声道 WAV，原生模型的编码器再按模型配置读为 16 kHz。输出为 48 kHz 单声道 PCM16 WAV。
- WAV 会检查已声明的数据块长度，避免把缺尾的录音配给完整原文。AAC/M4A 允许按流的有效时长去掉不足一帧的尾部填充，真实超过 30 秒的录音仍会被拒绝。
- 自定义参考需同时提供原文并确认授权。未指定时使用 [5.28 秒的合成测试音色](voxlab/voice/assets/yundou-neutral-v1.wav)。模型不会从音频自动转写。默认续读使用参考录音和原文，符合迁入的流式路径。
- `data/`、`outputs/`、`checkpoints/` 及 `models/` 均留在本机。合成结果和调优权重也可能体现说话人特征，请按授权范围保存。实验报告默认仅记录文本摘要。添加 `--include-text` 会将测试句写入本地试听页。
- 每条合成文字最多 20,000 字符，同时受 20 MiB PCM 输出上限约束（48 kHz 单声道 PCM16 约 218.45 秒）。按段数推算必然超限的任务会提前拒绝。实际生成时仍按字节数检查，请按自然段拆分长文。

## 设计对照实验

复制 [configs/compare.json](configs/compare.json) 到 `data/experiment.json` 后修改。用 `.\lab.cmd compare --config data/experiment.json` 运行。各条件使用同一个模型实例和同一组参考特征，交替正序和逆序，先预热一次。同一测试句和轮次共享种子。换轮次会换种子，便于对照多次采样。

| 配置项 | 含义 |
| --- | --- |
| `prompts`、`repeat`、`seed` | 测试句列表、轮数和起始种子 |
| `variants[].name` | 唯一实验名，用英文字母、数字、短划线和下划线 |
| `cfg`、`steps` | 引导强度、扩散采样步数。起点为 2.0 和 10 |
| `mode=continuation` | 用参考音频和对应文字续读 |
| `mode=reference` | 模型只使用参考音频的音色条件 |
| `mode=ref_continuation` | 同时使用音色条件和续读条件 |

`metrics.csv` 和 `report.json` 保存参数、模型版本、种子、合成耗时、音频时长、显存峰值、音量、削波、长度上限标记和文件校验值。RTF 等于生成耗时除以音频时长。原生计时排除模型加载、参考编码和写盘，包含实际生成和音频解码。若出现 `limit_reached=true`，请检查尾音。用同一设备、同一套测试句和种子对照，结合盲听检查读音、自然度与音色。盲听偏好保留在当前页面，刷新前可导出。

### 自动搜索和离线评估

[tune.json](configs/tune.json) 会展开 `cfg × steps × modes`，最多 64 组不同条件。工作台单次最多生成 256 条样音。命令行的 `synth`、`compare`、`tune`、`train-grid`、`benchmark` 可加 `--evaluate`。省略该选项可只合成。离线评估只处理本次实验的输出和已授权参考，不保存转写原文或声纹向量。字错率按 NFKC 归一化、忽略大小写与标点后的字符计算，数字符号与汉字读法可能被计为差异。相似度为 ECAPA 向量余弦，不能代替本人听感或用作身份认定。

此机已安装可选评估依赖。重建时先运行 `.\lab.cmd setup-eval`。将 [evaluation.py](voxlab/evaluation.py) 指定快照的 Qwen3-ASR-0.6B 及 speechbrain/spkrec-ecapa-voxceleb 两个公开模型完整目录放在 WSL 的 `~/.local/share/voxcpm2-lab/evaluation-models/`，按 Hugging Face Hub 目录结构保存。也可使用 WSL 或 Windows 用户已有的公开模型缓存，或在 WSL 设置 `VOXLAB_EVAL_HUB` 指向缓存根目录。评估前校验两份权重。实验不会自动下载模型。

### 暂停和恢复

下例用同一份配置生成前两条再恢复。将路径替换为终端打印的目录。恢复训练时同样传入原清单、授权、总步数、种子、学习率和 rank。恢复时无需再加原暂停参数。

```powershell
.\lab.cmd tune --config configs/tune.json --pause-after 2
.\lab.cmd tune --config configs/tune.json --resume outputs/原实验目录 --evaluate
.\lab.cmd train --manifest data/train.jsonl --consent --steps 100 --rank 8 --pause-after 20
.\lab.cmd train --manifest data/train.jsonl --consent --steps 100 --rank 8 --resume outputs/原训练目录
```

合成按条保存 WAV 和带摘要的记录，恢复时拒绝参数、参考、模型、生成代码、文本或已记录文件的变化。训练在第 1 步、之后默认每 25 步和主动暂停时写入检查点，保留最近两份。用 `--checkpoint-every` 修改间隔。异常退出后从可校验的检查点重算其后的更新，尚未写入第一份时按原计划重跑。检查点包含优化器与适配器参数，请按授权范围保存。

## 微调 LoRA

先用 `.\lab.cmd lora-smoke` 验证单步更新。正式训练在 `data/train.jsonl` 中每行提供一条录音相对路径及对应原文。录音应放在该清单所在目录或其子目录。另留未参加训练的参考与测试句。

```jsonl
{"audio":"clips/001.wav","text":"傍晚的风从河面吹了过来。"}
{"audio":"clips/002.wav","text":"请把窗边的那盆花移到桌上。"}
```

```powershell
.\lab.cmd train --manifest data/train.jsonl --consent --steps 100 --rank 8 --lr 0.0001 --seed 42
# 将下行路径替换为该次训练打印的文件
$adapter = 'outputs/本次训练目录/lora_weights.safetensors'
.\lab.cmd synth --lora $adapter --text "这是一句没有参与训练的测试文字。"
.\lab.cmd compare --config configs/compare.json --lora $adapter --include-text
```

训练会在加载模型权重前逐行检查路径、录音完整性、解码、时长、音量和分词后的训练长度。有问题时按原清单行号汇总，修正后再运行。训练中会复核录音摘要，预检后不要替换文件。预检会增加一次全量解码，内存中只保留清单和摘要。

训练示例的 100 步只演示命令格式。训练命令的 `--steps` 是优化器更新次数，每步一个样本，按种子洗牌，耗尽后重排。当前配方仅训练语言模型与局部扩散模型注意力层的 LoRA，冻结基座和 AudioVAE。支持 rank 4、8、16、32，alpha 为 rank 的两倍。训练日志写入 `loss.jsonl`。完整运行后保存一个适配器并逐张量回读。回载要求本项目生成且与当前版本匹配的 safetensors。

批量试验使用相同训练集和留出文本。最多 16 个 rank 与学习率组合。请自行隔离训练与留出数据，程序仅额外检查完全重复的文本。中断后可使用原参数加 `--resume outputs/原搜索目录`。每个 `trial-XX/validation` 下有基座和适配器的配对结果。未启用评估时只按 RTF 排序。

```powershell
.\lab.cmd train-grid --manifest data/train.jsonl --consent --ranks 4 8 --rates 0.0001 --steps 100 --config configs/benchmark.json --evaluate
```

传入 `--lora` 后，`compare` 会为每个参数条件分别生成关闭和打开适配器的样音。默认推理不加载任何试验权重。请保留基座权重，按实验目录管理适配器。

## 复测流式框架

本机 40 次配对请求中，收到首个 PCM 块的中位数从 135.4 降到 **83.4 毫秒**。第一块通常包含 160 毫秒音频，后续补齐前 480 毫秒，再按原窗口输出。客户端应按实际字节数连续播放。网络可能合并或拆分音频块。首包可能含有自然停顿，首个明显信号的到达中位数为 187.1 毫秒。详见[首包延迟与回归](docs/首包延迟与回归.md)。

`.\lab.cmd serve` 默认用内置合成参考完成一次短句生成，输出直接丢弃。等待网关就绪后再发送第一句。`/v1/voice/status` 的 `warmup_ms` 记录启动预热耗时。为保留冷启动路径或复现实验请求顺序，可执行 `.\lab.cmd serve --no-warmup`。预热会消耗一次引擎随机序列，`smoke` 与 `benchmark` 保留各自的测试顺序。

升级旧环境时请先退出原网关，执行 `.\lab.cmd stop`、`.\lab.cmd setup`、`.\lab.cmd doctor`。旧版常驻进程需要重启才会加载新策略。补丁只应用在该项目的 WSL 专用环境，保留原文件备份。重新安装时会直接核对当前环境与锁文件，旧回执不能代替依赖检查。

流式服务为每段预留 1024 个生成 token。模型共 2048 个位置，参考音频块数、原文与目标分词、音频起始标记共用另外 1024 个位置。注册时先检查参考，合成前再检查实际段落。收到上下文超限提示时请缩短参考或拆分目标文字。

切换音色前先完成或取消当前请求，收到 `session.configured` 后再发送文字。配置失败会清空旧选择，必须重新配置。请求编号只需在本连接内唯一。网关为每次合成生成独立的引擎编号，并检查每段的格式、字节数、错误标记和结束事件。

推理进程禁用跨请求的录音缓存。HTTP 完整输入分成至少 3 段时，网关在本次请求内复用一条上游连接和一次参考解码。结束、取消或断开后释放。删除档案会撤销访问并终止关联会话。删除不会移除调用者保留的原始文件、输出 WAV 或适配器。

可用 `.\lab.cmd serve --no-http-reuse` 对照原先的逐段上传方式。查看响应头 `X-TTS-Transport`、`X-TTS-Segments`、`X-TTS-Queue-MS` 可以确认实际路径、段数和排队时间。执行 `.\lab.cmd benchmark --repeat 2`，在报告里查看 `first_audio_ms`、`first_480_ms` 与 `first_active_ms`，分别对应收到首块、累计 480 毫秒和首个幅度达到阈值的样本。

专用环境的运行时补丁还会修正流式 PCM 的 48 kHz 采样率声明，并让工作进程空闲时定期检查退出信号。引擎版本、安装位置或上游代码与补丁不匹配时，启动会停止并报错。

原生调优直接调用 [VoxCPM2 源码](vendor/VoxCPM/voxcpm/model/voxcpm2.py)。流式服务沿用 vLLM-Omni、[部署配置](scripts/voxcpm2/deploy.yaml) 和版本限定的取消补丁。迁入的 vLLM-Omni 版本在内部使用 CFG 2.0 和 10 步。原生实验的参数和 LoRA 不会自动发布到流式服务。

```powershell
# 第一终端，按 Ctrl+C 退出
.\lab.cmd serve

# 第二终端，使用合成参考音色创建临时档案，合成，删除档案
.\lab.cmd python examples/stream.py
```

- 网关只监听 `127.0.0.1:18192`，推理引擎只监听 `127.0.0.1:18191`。它们使用各自的 Bearer 凭据。网关客户端读取 WSL 专用目录的 `state/gateway.key`，示例会自动读取。请不要把密钥放在 URL、源码或日志中。
- 单用户本机网关支持 `GET /v1/voice/status`、`GET/POST /v1/voice/profiles`、`DELETE /v1/voice/profiles/{id}`、`POST /v1/voice/tts/stream`、`WS /v1/voice/tts/stream/ws`。音色档案仅在网关进程内有效，删除或退出即清理。未接入机器人账号、跨域网页票据或个人数据库。
- [HTTP 示例](examples/stream.py) 在完整读完 PCM 后封装为 WAV。WebSocket 客户端通过请求头认证，依次发送 `session.configure`、`text.append`、`text.commit`。只在收到匹配请求的 `session.done` 且 `status=completed` 时计作完成。取消后立即按 `playback.clear` 清空待播音频。`speech.cancelled.upstream_acknowledged` 记录引擎是否回执。[完整交互样例](voxlab/smoke.py)
- `serve`、`smoke` 和 `benchmark` 共享临时引擎。最后一个临时使用者退出后关闭，守护进程定期检查异常退出。`.\lab.cmd start` 会把引擎设为手动常驻，`.\lab.cmd status` 显示运行状态。显式 `.\lab.cmd stop` 会停止本项目的引擎并影响所有使用者。原生实验与流式引擎互斥，运行 `benchmark --evaluate` 前请退出其他使用者和常驻引擎，确保评估阶段能独占 GPU。

## 环境与迁移

1. 模型位于 `models/VoxCPM2`，共 8 个文件。每次加载前按已审阅清单校验大小和 SHA-256。Windows 大文件优先从 NTFS 直接计算哈希，无法调用时回退到 Python。不要将训练结果放入模型目录。
2. Python 虚拟环境、推理缓存、密钥和状态属于 WSL 的 `~/.local/share/voxcpm2-lab/`，约 9 GiB。实际导入的模型实现优先指向 `vendor/VoxCPM/voxcpm`。其中含模型、推理、训练、LoRA 和数据处理代码，保留[许可证](vendor/VoxCPM/LICENSE)与[源文件摘要](vendor/VoxCPM/SHA256SUMS)。
3. Windows 入口默认使用 WSL2 的 Ubuntu-24.04。重建环境需要 NVIDIA GPU、可用的 WSL CUDA、`/usr/bin/python3.12` 和 venv。保留项目中的模型副本后运行 `.\lab.cmd setup`，全新环境会按 [WSL 软件清单](requirements-tts-wsl.lock) 下载安装依赖。恢复测试工具用 `.\lab.cmd setup-tests`。若模型未随源码复制，可通过 `setup --model-cache /mnt/e/.../VoxCPM2` 指向同 revision 的完整文件目录。模型不会随 Git 提交。
4. [迁移清单](docs/source-manifest.json) 记录原工程工作区快照摘要。项目未复制账号、密钥、个人档案、聊天历史、声纹、ASR、机器人后端或其他业务数据。与本机调参无关的服务不需要启动。
