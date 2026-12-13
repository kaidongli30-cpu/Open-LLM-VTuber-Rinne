# Open-LLM-VTuber-Rinne

凛祢桌宠支持文字和语音对话、换装、长期记忆以及其他许许多多你能想到的功能，并且有越来越多的功能在慢慢加入，作者的目的是让园神凛祢越来越像一个人类一样陪伴在你的身边。本指南介绍 Windows 桌面客户端的安装和使用。

## 最近更新

| 版本 | 发布日期 | 主要变化 |
| --- | --- | --- |
| [3.0.4](CHANGELOG.md#304---2026-12-13) | 2026-12-13 | 设置和桌宠右键菜单新增「支持开发者」。Windows 智能应用控制开启时会提示。 |
| [3.0.3](CHANGELOG.md#303---2026-12-12) | 2026-12-12 | 更新时补问是否导入旧资料，记忆页可发起导入。桌面和安装列表统一显示 Rinne's Eden。 |
| [3.0.2](CHANGELOG.md#302---2026-12-11) | 2026-12-11 | 预发布。能把 2.x 的聊天、日记、记忆、相册和设置搬过来；缺密钥时不再往外发请求、设置里说清用不了；慢网下载不再中途放弃；本机 Ollama 聊天能启动了。 |
| [3.0.1](CHANGELOG.md#301---2026-12-11) | 2026-12-11 | 预发布。修好了第一次打开时密钥框打不进字、粘贴不进的问题；只换客户端，后台和运行文件不变。 |
| [3.0.0](CHANGELOG.md#300---2026-12-10) | 2026-12-10 | 预发布。不用再装 Git、uv、Ollama、7-Zip：装好安装包，第一次打开自动准备；只填一把 DeepSeek 密钥就能聊天、联网搜索和整理记忆；新的记忆系统、设置窗口、自动更新。 |
| [2.2.0](CHANGELOG.md#220---2026-11-01) | 2026-11-01 | 加入 67 张 Live Mode 游戏场景背景和默认关闭的 Anthropic／OpenAI 官方通道，减少每轮模型调用，QQ 回复改成短句；客户端界面沿用上一版。 |
| [2.1.3](CHANGELOG.md#213---2026-10-26) | 2026-10-26 | 修复新建聊天后的当天记忆、重复追问、时间标记外露和视频中断处理；客户端界面沿用上一版。 |
| [2.1.2](CHANGELOG.md#212---2026-10-20) | 2026-10-20 | 改进旧事日期判断、资料库查找与读取反馈、重复回复和对话打断处理；修正客户端版本显示。 |
| [2.1.1](CHANGELOG.md#211---2026-09-30) | 2026-09-30 | 修复旧版升级失败和大量误报选择框，改善设置保留、更新下载、周记月记与长期记忆。 |

[查看完整更新日志](CHANGELOG.md) · [下载 3.0.4（魔搭）](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop) · [下载 3.0.4（GitHub）](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.4) · [2.x 用户请看这里](#upgrade)

## 建议配置

| | 最低 | 推荐 |
|---|---|---|
| 系统 | Windows 10/11 64 位 | 同左 |
| 硬盘 | 空出 20 GB | 空出 30 GB |
| 内存 | 16 GB | 32 GB |
| 显卡 | 不需要 | NVIDIA 4 GB 以上（装显卡版语音，说话快约 3 倍） |
| 网络 | 第一次打开要下载约 5 GB；聊天要能连上 DeepSeek | 同左 |

处理器没有硬性要求，越快她开口前等得越短。

## 1. 下载和安装

3.0.4 只有 Windows 10/11 64 位的安装包，大小约 0.4 GB。两个下载地址内容一样，国内一般魔搭更快：

- 魔搭：<https://www.modelscope.cn/models/MoneShizuka/rinne-desktop>，下载 `open-llm-vtuber-3.0.4-setup.exe`。
- GitHub：<https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.4>。

双击安装即可，不需要先装别的软件。安装包没有做代码签名，Windows 可能弹出“已保护你的电脑”：点“更多信息”，再点“仍要运行”。

## 2. 第一次打开

第一次打开会请你选一个放凛祢文件的位置（路径越短越好，**最长 63 个字符**，建议放在盘符根目录下，如 `D:\Rinne`；不要放在桌面、下载、文档或网盘同步文件夹里）。选好后程序自己下载并核对运行文件：

- 先下约 3.5 GB：Python 环境、凛祢的声音、语音识别、搜索工具和默认的夏季校服；
- 之后在后台再下约 1.6 GB：记忆检索模型和另外 4 套衣服；
- 全部装好后，你选的位置里约占 13 GB（下载过程中还要临时多占一些），请至少留出 20 GB 空闲。选盘符根目录或已经有别的东西的文件夹时，程序会在里面建一个 `RinneEden` 文件夹。

主下载源是魔搭，慢了或不可用会自动换成备用来源（GitHub 等）；中途断了，重新打开会接着下。下好之后你会看到一个提示：还差一把 DeepSeek 密钥。

## 3. 填 DeepSeek 密钥

打开「设置 › 模型与密钥」，填入自己的 DeepSeek 密钥，可以先点「测试」，再点「保存」。没有密钥的话，去 <https://platform.deepseek.com/api_keys> 注册并创建一把（要先充一点钱）。

这一把密钥管聊天、翻译、记忆整理和联网搜索，按用量计费：日记、记忆整理这些后台的活每天大约几毛钱，聊天按聊多少另算；设置里能看今天花了多少，也能设每天的提醒线，到了会提醒你，不会替你拦下。

保存后，按提示重启凛祢，密钥才会生效。

## 4. 能做什么

下面的默认值和位置都来自 3.0.0 的设置窗口和 `conf.yaml`。

- **聊天**：默认用 DeepSeek，聊天时关思考，回得快也省钱。
- **说话和声音**：点输入栏的麦克风说话，或按 F8 开始、再按 F8 提交；识别和凛祢的声音都在你自己的电脑上运行，第一次打开时自动下载。
- **桌宠和窗口**：托盘菜单里切 Pet Mode（桌宠）和 Window Mode（窗口，带游戏样式的 Live Mode 对话框和 67 张游戏场景背景，也能选自己的图）。
- **换装**：「设置 › 形象与换装」里有 9 套衣服，5 套游戏服装、4 套作者自制（睡衣、棉服、水手服、泳装）；她说完话才会换。
- **联网搜索**：她需要时会上网搜，走 DeepSeek 的搜索接口（用同一把密钥，按次收一点钱）；「设置 › 模型与密钥」里有开关，默认开。
- **日记和记忆**：每次启动先为前一天写日记初稿，你在启动窗口确认或修改后才进入记忆；之后每天更新「个人背景」、整理「事件」，日记确认后在后台补写周记和月记；聊天时按需找旧事。这些都能在「设置 › 记忆」里看和改，用的都是同一把 DeepSeek 密钥。
- **相册和文件**：「设置 › 相册和文件」管理她收到和保存的照片、视频和文件，她需要时能翻找。
- **自定义指令**：「设置 › 记忆 › 自定义指令」写你希望她始终遵循的规则，不保证一定遵守。
- **今日花费**：客户端显示今天花了多少，可以设每天的提醒线。
- **看图、看屏幕、看视频、陪看**：输入栏有摄像头和屏幕共享按钮；看视频和陪看需要你自己的 Gemini 密钥，陪看还要装 PotPlayer。
- **QQ 聊天**：可选，用官方 QQ Bot 或 NapCat 接个人小号，见 [QQ 说明](public_docs/QQ_SETUP.md)，不在安装包里。

## 5. 进阶设置 （可选）

「设置 › 模型与密钥 › 高级」里可以：

- **换聊天服务**：中转站（任何 OpenAI 兼容服务，填地址、模型和密钥），或者 Anthropic 官方、OpenAI 官方。官方通道默认关；官方密钥只从 Windows 用户环境变量 `RINNE_OFFICIAL_ANTHROPIC_KEY`、`RINNE_OPENAI_API_KEY` 读取，窗口里只显示“已填”还是“未填”，不能在那里输入。
- **看视频**：展开「Gemini 设置」，填密钥、地址和模型，再打开「看视频」。
- **记忆系统模型**：日记、个人背景、每日事件可以各自换模型；整理记忆需要较强的模型，不建议用本地模型。不过现在本地模型已经越来越强（比如新出的 Qwen4-35B-A3B），想必不久之后就可以摆脱 API，让凛祢完全本地运行，作者也一直在关注本地模型的新闻，持续测试。但作者目前的电脑是 RTX 4060(8GB)，GPU 有点小，所以尝试几十 B 的本地模型能力有限。
- **博查搜索**：可选，在 `conf.yaml` 里填博查密钥才会用。博查是以前 Deepseek 还没有搜索 API 的时候用的，现在已经弃用，只是曾经的功能保存了下来。

修改 `conf.yaml` 要保存并重启凛祢才生效。`conf.yaml` 在你选的位置里的 `data` 文件夹中。

## 6. 让语音用显卡 （显卡充足时可选）

默认用 CPU 合成语音，没有显卡也能用，只是慢一些。有 NVIDIA 显卡、空闲显存 2 GB 以上时可以改用显卡。在作者的 RTX 4060 笔记本上实测：约 3 秒的一句话，CPU 要约 3.8 秒、显卡约 1.3 秒；约 10 秒的话，CPU 约 12 秒、显卡约 4 秒；多占约 1.9 GB 显存。

下面用 `D:\Rinne` 代表你选的位置：

1. 退出凛祢（托盘菜单里点 Exit）。
2. 在 PowerShell 里运行下面这一行。要下载约 2.6 GB，网络不好中断了就再运行一次：

   ```powershell
   D:\Rinne\runtime\voice\runtime\python.exe -m pip install --no-deps --timeout 600 torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.0+cu118 --index-url https://download.pytorch.org/whl/cu118
   ```

3. 用记事本打开 `D:\Rinne\runtime\voice\GPT_SoVITS\configs\tts_infer.yaml`，把最上面 `custom:` 下面的 `device: cpu` 改成 `device: cuda`，`is_half: false` 改成 `is_half: true`，保存。
4. 重新打开凛祢。

想改回 CPU，把第 3 步的两行改回原样。以后某次更新如果重新下载了语音包，要再做一遍。

## 7. 开发者和排错

- 「设置 › 通用 › 高级」里打开「开发者选项」，会出现「打开后台窗口」，点它弹出一个命令窗口，实时显示后台的输出；关掉它不影响凛祢。
- 日志：后台日志在你选的位置的 `data\logs\` 下，客户端日志在 `data\logs\client\` 下，首次安装日志在 `%APPDATA%\open-llm-vtuber\logs\first-run.log`。

<a id="upgrade"></a>
## 8. 2.x 老用户

按第 1 节下载安装新版，第一次打开时点「选择旧版文件夹」，选原来的凛祢文件夹，聊天、日记、记忆就搬过来了；之后也能从「设置 › 记忆」或「设置 › 通用 › 高级 › 从旧版导入」开始。

## 9. 常见问题

- **下载很慢或失败**：程序会自动换来源；还不行就重新打开接着下，或者开代理后再试。
- **杀毒软件报毒**：安装包没有签名，个别杀毒软件会拦；可以核对 SHA-256（写在魔搭 `rinne-desktop` 页的 `rinne-update.json` 里），确认无误后放行。
- **显存不够**：默认用 CPU 说话，不占显存；改用显卡后显存不够时改回 CPU。
- **怎么卸载**：用 Windows 的“设置 › 应用”卸载程序。你选的位置里的运行文件（约 13 GB）和聊天、日记、记忆都会留下。不要了，到那个位置删掉 `runtime`、`downloads`、`updates` 三个文件夹；`data` 里是你的聊天和记忆，想清楚再删。
- **数据放在哪**：你第一次打开时选的位置下的 `data` 文件夹。
- **怎么反馈**：在 [Issues](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne/issues) 里写，说清楚版本、做了什么、看到什么。

## 10. 从源码运行

想自己改代码的话：

```text
git clone --recurse-submodules https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne.git
cd Open-LLM-VTuber-Rinne
uv sync
uv run run_server.py
```

桌面客户端的源码在[前端仓库](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend)的 `source` 文件夹里，开发方法见它的 README。项目的更多说明在 `public_docs`。

## 11. 许可和致谢

- 项目代码按 [MIT](LICENSE.txt) 授权；桌面客户端按 [Open-LLM-VTuber License 1.0](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/blob/main/LICENSE)（Apache-2.0 加附加条件）授权。
- 作者自制的 4 套服装按 [CC BY-NC 4.0](assets/rinne-original-outfits/LICENSE.md) 授权，商业使用需另行获得作者许可。
- 游戏服装的运行资源由游戏《DATE A LIVE Rio Reincarnation》的立绘数据转换而来，权利属于原权利人，仅供个人学习和非商业使用，与官方无关。
- 凛祢的声音是爱好者训练的声线，仅供个人学习和非商业使用，不得用来冒充真人或他人、伪造录音、诈骗、骚扰或误导他人，详见魔搭 `rinne-voice` 页。
- Live2D 样本模型按 [Live2D 的许可](LICENSE-Live2D.txt)；界面字体是霞鹜文楷屏幕阅读版（SIL OFL 1.1）。
- 项目基于 [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber)，语音合成用 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)，语音识别用 sherpa-onnx 的 SenseVoice。

## 支持开发者

如果你喜欢凛祢，可以用微信扫一扫，请开发者喝杯奶茶。

<img src="docs/images/wechat-reward.jpg" alt="微信赞赏码" width="256">

作者：<img src="docs/images/avatar-moneshizuka.png" alt="" width="26" height="26" align="middle"> MoneShizuka（いざよい_みく）、<img src="docs/images/avatar-claude.png" alt="" width="26" height="26" align="middle"> Claude（Anthropic）、<img src="docs/images/avatar-codex.png" alt="" width="26" height="26" align="middle"> Codex（OpenAI）<br>
<sub>头像图：@hhxk233（Claude、Codex）、@date_a_sketch（MoneShizuka）</sub>
