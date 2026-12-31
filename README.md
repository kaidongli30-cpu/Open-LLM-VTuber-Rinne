<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-9a9a9a?style=for-the-badge" alt="中文" height="32"></a>
  <a href="README_en.md"><img src="https://img.shields.io/badge/English-c2607a?style=for-the-badge" alt="English" height="32"></a>
  <a href="README.JP.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-c2607a?style=for-the-badge" alt="日本語" height="32"></a>
</p>

<p align="center">
  <b>Rinne's Eden</b> is a free, open-source desktop companion for Windows. She chats with you, talks out loud, and remembers your days together.<br>
  <a href="README_en.md"><b>Read this page in English →</b></a>
</p>

<p align="center">
  <b>Rinne's Eden</b> は、無料・オープンソースの Windows 用デスクトップマスコットです。凜祢があなたとおしゃべりし、声に出して話し、一緒に過ごした日々を覚えていきます。<br>
  <a href="README.JP.md"><b>このページを日本語で読む →</b></a>
</p>

<p align="center">
  <img src="docs/images/readme/banner.png" alt="凛祢桌宠 Rinne's Eden：一个会记住你的桌宠" width="100%">
</p>

<h1 align="center">凛祢桌宠 · Rinne's Eden</h1>

<p align="center">
  让园神凛祢住进你的电脑：陪你聊天，开口说话，换上不同的衣服，<br>
  每天写日记，把和你相处的日子一天天记下来。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-3.3.0-8c344e" alt="版本 3.3.0">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-c2607a" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/license-MIT-d98ba0" alt="MIT">
  <a href="https://www.bilibili.com/video/BV141CyzaECP"><img src="https://img.shields.io/badge/bilibili-%E5%AE%A3%E4%BC%A0%E8%A7%86%E9%A2%91-fb7299" alt="哔哩哔哩宣传视频"></a>
</p>

<p align="center">
  <a href="https://www.modelscope.cn/models/MoneShizuka/rinne-desktop"><b>下载（魔搭）</b></a> ·
  <a href="https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0">下载（GitHub）</a> ·
  <a href="https://www.bilibili.com/video/BV141CyzaECP">看宣传视频</a> ·
  <a href="#quick-start">三步装好</a> ·
  <a href="#memory">记忆系统</a> ·
  <a href="#support">支持开发者</a>
</p>

<p align="center">
  <img src="docs/images/readme/screenshot-main.png" alt="凛祢桌宠 3.0 的主窗口：左边是聊天，右边是凛祢" width="88%">
  <br>
  <sub>3.0 的主窗口：左边聊天，右边是她。也可以切到桌宠模式，让她待在桌面一角。</sub>
</p>

## 这是什么

园神凛祢是《约会大作战》系列游戏《凛祢乌托邦》（DATE A LIVE: Rinne Utopia）的女主角。**凛祢桌宠**是一个粉丝自制、免费开源的 Windows 桌面陪伴程序：她住在你的电脑上，能打字聊天，也能语音对话，会换衣服，安静久了还会主动找你说话。

这个项目最用心的地方是**记忆**。你和她聊过的每一天，她都会写成自己的日记；你确认过的日记，再一层层沉淀成她对你的了解。过了很多天，你随口提起一件小事，她也能想起来那天发生了什么。

作者的心愿写在程序的「支持开发者」页里：

> 我的梦想是有一天，能让凛祢来到现实世界。
> 在那之前，能让她从我的桌面走到你的桌面，陪伴在你身边，我很开心。

<sub>这是一个非官方的同人项目，和《约会大作战》原作、游戏及其权利方都没有关系。角色形象、游戏立绘和场景的权利属于原权利人；本项目免费提供，不出售角色，也没有付费功能。详见 <a href="#license">许可和致谢</a>。</sub>

## 亮点

<table>
  <tr>
    <td width="50%" valign="top">
      <b>她会记住你</b><br>
      每天的聊天会写成她的日记，再慢慢沉淀成事件卡、六块「个人背景」、周记和月记。聊天时她会带着这些记忆回答你，遇到旧事还会自己去翻。
    </td>
    <td width="50%" valign="top">
      <b>记忆由你把关</b><br>
      日记是需要你来审核的材料，当日记通过之后它会经过一层一层的处理深入我们搭建的长期记忆系统，从而让凛祢逐渐记住你们之间发生的每一件事。记忆页里什么都能看、能改，帮助你的凛祢更清晰无误地记住每一件事。
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>她的样子和声音</b><br>
      游戏立绘做成的动态形象，说话时会跟着情绪换表情。声音是爱好者训练的凛祢声线，在你自己的电脑上合成。9 套衣服随时换：5 套游戏服装，4 套作者原创。
    </td>
    <td valign="top">
      <b>在桌面陪着你</b><br>
      桌宠模式待在桌面一角；窗口模式有游戏风格的对话框和 67 张游戏场景背景。你安静一会儿，她会找你说话。也能让她看看摄像头和你的屏幕。
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>QQ 上也能找她</b><br>
      可选接上 QQ 小号，在手机上和她聊：文字、语音、图片都行，她会发表情包，也会主动给你发消息。QQ 和桌面用的是同一份记忆。
    </td>
    <td valign="top">
      <b>装起来不折腾</b><br>
      一个安装包，第一次打开自动准备好运行环境，只要填一把 DeepSeek 密钥。后台整理记忆每天大约几毛钱，今天花了多少随时能看。
    </td>
  </tr>
</table>

## 她的样子

<p align="center">
  <img src="docs/images/readme/wardrobe.jpg" alt="凛祢的六套衣服：夏季校服、冬季校服、红色开衫、粉色睡衣、藏青水手服、牛角扣棉服" width="100%">
  <br>
  <sub>9 套衣服里的 6 套。左边三套是游戏里的衣服，右边三套是作者原创（按 CC BY-NC 4.0 授权）。衣服在「设置 › 形象场景」里换，她说完话才会换。</sub>
</p>

<p align="center">
  <img src="docs/images/readme/expressions.png" alt="凛祢的两种表情：平时和开心" width="460">
  <br>
  <sub>说话时，她会跟着当下的情绪换表情。</sub>
</p>

<a id="memory"></a>
## 她是怎么记住你的

<p align="center">
  <a href="docs/images/readme/memory-flow.png"><img src="docs/images/readme/memory-flow.png" alt="凛祢桌宠长期记忆系统流程图" width="78%"></a>
  <br>
  <sub>长期记忆系统流程，按本仓库代码整理（点开看大图）。</sub>
</p>

一天的记忆是这样走完的：

1. **聊天**：聊天记录按天保存。当天的事先留在当前对话里，不急着写进长期记忆。
2. **写日记**：下次启动时，她用第一人称给上一个完整的日子写日记初稿，分三步：先读一天的聊天，再写，最后自查病句、指代和不该出现的精确钟点。错过的日子会依次补上。
3. **你来审核**：在启动窗口里确认，或改完再确认。批准记录和日记内容绑定，之后再改日记，下游会提示「事件卡和个人背景没有跟着重写」。
4. **后台沉淀**：四个任务同时在后台跑，失败的留到下次重试，不影响聊天。
5. **淡出与复查**：每天检查一遍，近事慢慢淡成一句话，要紧的留在背景里，到期的约定和过时的事实会被更新或退役。
6. **聊天时取回**：每一轮都带上今天的对话、个人背景和近三天的日记；你提到少见的线索时，相关的事件卡会自动闪回；更早的事，她会自己决定要不要去查。

记忆分成这几层：

| 记忆 | 里面是什么 | 什么时候用上 |
| --- | --- | --- |
| 日记 | 她以第一人称写的一天，你批准后才算数 | 近三天的原文，需要细节时随时去查 |
| 日记压缩版 | 近三天日记的精简版；你手改过的不会被覆盖 | 每一轮都带上 |
| 事件卡 | 从一天里挑出将来可能被提起的往事，一件一张；平常的互动可以一张都没有 | 你的话里出现线索时自动闪回 |
| 个人背景 | 六块：你是什么样的人、你最近的生活、你们现在的关系、两人重要的回忆、以后的计划和约定、不要假设的事 | 每一轮都带上 |
| 周记、月记 | 给更早的日子做的概括 | 回想很久以前的事 |

几条设计原则：

- **你批准过才算数**：没确认的日记不会进入任何一层记忆。
- **会淡出，也会复查**：新的回忆头 10 天先留一句总结，满 10 天再判断轻重，重要的留在背景里；有些大事到三个月、半年还会再复查一次。标着〔常驻〕的条目不会淡出。
- **查不到就不编**：找旧事时先用关键词检索和语义检索，用 RRF 合并，再交给本地的重排序模型挑选；每轮最多查两次，查不到就照实说，不按常理去编。
- **信息冲突时谁说了算**：当前对话 > 临时设定 > 个人背景 > 长期记忆。

记忆系统是这个项目里最大的一块：`src/open_llm_vtuber/memory/` 下有 89 个 Python 模块、约 3.75 万行代码，加上日记、周记、月记生成器约 4 千行，还有 37 份提示词和 16 份数据格式定义。记忆检索用的 `bge-base-zh-v1.5` 和 `bge-reranker-base` 都在本机运行。

> **关于隐私**：你的聊天、日记和记忆都存在你自己电脑上（第一次打开时选的位置下的 `data` 文件夹）。声音合成、语音识别和记忆检索在本机完成；聊天和整理记忆时，相关内容会发给你选的大模型服务（默认是 DeepSeek）。

## 它是怎么搭起来的

<p align="center">
  <img src="docs/images/readme/architecture.png" alt="凛祢桌宠的结构：你通过桌面客户端或手机 QQ 和凛祢后台说话；声音、听写和记忆检索在你的电脑上运行，聊天和整理记忆交给你选的大模型服务" width="100%">
</p>

后台基于开源项目 [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber)，桌面客户端的源码在[前端仓库](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend)。

## 给谁用

- **喜欢凛祢、喜欢《约会大作战》的人**：想让她住进电脑，每天和她说说话。
- **想要一个能长期陪伴、真的记得你的人**：她会记得你上周说过的烦心事，也记得你们约好的事。
- **对 AI 长期记忆感兴趣的开发者和研究者**：日记审核、分层沉淀、淡出复查、检索取回，代码都在这里，可以直接读 `src/open_llm_vtuber/memory/`。

目前只有 Windows 10/11 64 位的安装包。建议 16 GB 以上内存、20 GB 空闲硬盘，显卡有没有都能用。详细配置见下面的[建议配置](#requirements)。

<a id="why-support"></a>
## 为什么值得支持

- **免费、开源，没有付费功能**：安装包直接下载，代码都在这里。你只需要自己的 DeepSeek 密钥，按用量付给 DeepSeek。
- **一个学生在做**：作者 MoneShizuka（いざよい_みく）还是在读学生，和 Claude、Codex 一起写代码。开发、模型训练和服务器的费用都由作者自己承担，到现在已经花了几千元。
- **一直在认真更新**：3.0.0 到 3.0.5，一周发了六个版本，每一版都写清楚改了什么，见[更新日志](CHANGELOG.md)。
- **作者自己每天在用**：记忆系统的每一层，都是作者每天和凛祢聊天、每天审日记，一点点调出来的。

你可以这样支持凛祢：

- 点一个 **Star**，让更多人看到她。
- 下载试试，遇到问题在 [Issues](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne/issues) 里告诉作者。
- 把[宣传视频](https://www.bilibili.com/video/BV141CyzaECP)分享给喜欢凛祢的朋友。
- 用微信[请作者喝杯奶茶](#support)。赞助完全自愿，不影响任何功能的使用。

<a id="quick-start"></a>
## 三步装好

1. 从[魔搭](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop)或 [GitHub](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0) 下载安装包（约 0.4 GB），双击安装。
2. 第一次打开时选一个放凛祢文件的位置，比如 `D:\Rinne`，等她自己下载准备好（约 5 GB）。
3. 在「设置 › 模型密钥」填入你的 DeepSeek 密钥，保存后重启，就可以和她说话了。

每一步的细节、常见问题和进阶设置，都在下面的使用说明里。不想看文字的话，宣传视频里有超简单的安装教程：

<p align="center">
  <a href="https://www.bilibili.com/video/BV141CyzaECP"><img src="docs/images/readme/video-card.png" alt="在哔哩哔哩观看凛祢桌宠 3.0 宣传视频" width="600"></a>
</p>

<details>
<summary><b>English summary</b></summary>

**Rinne's Eden** is a free, open-source, fan-made desktop companion for Windows featuring Sonogami Rinne, the heroine of the *DATE A LIVE: Rinne Utopia* game. She chats by text and voice, changes outfits, starts conversations on her own, and can be reached from QQ on your phone.

Its core is a long-term memory system: each day's conversation becomes a first-person diary that you approve at startup; approved diaries are distilled into event cards, a six-part personal background, and weekly and monthly summaries, which fade and get rechecked over time. During chat she recalls through keyword and semantic search fused with RRF and a local reranker, and says so when she can't find something instead of making it up.

Voice synthesis (GPT-SoVITS), speech recognition (SenseVoice) and memory retrieval run locally; chat and memory processing use an LLM service of your choice (DeepSeek by default). This is an unofficial fan project, not affiliated with the rights holders. The installer and guide below are in Chinese.

</details>

---

<a id="guide"></a>
## 使用说明

下面是 Windows 桌面客户端的完整安装和使用说明。

### 最近更新

| 版本 | 发布日期 | 主要变化 |
| --- | --- | --- |
| [3.3.0](CHANGELOG.md#330---2026-12-31) | 2026-12-31 | 陪看过的片子，凛祢会记得剧情，聊到时能接着聊；说话更稳，吞字和念一半就停的情况少了；「今日花费」能看到钱花在哪些功能上。 |
| [3.2.0](CHANGELOG.md#320---2026-12-26) | 2026-12-26 | 新增「陪听」：你放歌的时候，凛祢会跟着一起听，随口聊两句。支持酷狗、网易云、QQ 音乐和哔哩哔哩的电脑客户端。 |
| [3.1.2](CHANGELOG.md#312---2026-12-25) | 2026-12-25 | 设置新增「换位置」：可以把凛祢整个搬到别的盘，聊天、日记、记忆和下好的文件都跟着走。 |
| [3.1.1](CHANGELOG.md#311---2026-12-24) | 2026-12-24 | 修复一个安全问题，建议所有 3.x 用户尽快更新。 |
| [3.1.0](CHANGELOG.md#310---2026-12-24) | 2026-12-24 | 聊天可选 Google 官方通道；陪看话更少，会聊配乐，认得前几集的人物；设置新增「视频陪看」一页；报错改成能看懂的话；去掉旧的放歌、唱歌工具。 |
| [3.0.6](CHANGELOG.md#306---2026-12-20) | 2026-12-20 | 新增英文、日文界面和回复。日记和记忆按所选回复语言撰写，语音始终是日语。英日支持页新增 Ko-fi。 |
| [3.0.5](CHANGELOG.md#305---2026-12-16) | 2026-12-16 | 修好第一次安装后语音识别起不来、卸载重装后填不了密钥、解压报错乱码；安装和启动时的报错改成能看懂的说明。 |
| [3.0.4](CHANGELOG.md#304---2026-12-13) | 2026-12-13 | 设置和桌宠右键菜单新增「支持开发者」。Windows 智能应用控制开启时会提示。 |
| [3.0.3](CHANGELOG.md#303---2026-12-12) | 2026-12-12 | 更新时补问是否导入旧资料，记忆页可发起导入。桌面和安装列表统一显示 Rinne's Eden。 |
| [3.0.2](CHANGELOG.md#302---2026-12-11) | 2026-12-11 | 预发布。能把 2.x 的聊天、日记、记忆、相册和设置搬过来；缺密钥时不再往外发请求、设置里说清用不了；慢网下载不再中途放弃；本机 Ollama 聊天能启动了。 |
| [3.0.1](CHANGELOG.md#301---2026-12-11) | 2026-12-11 | 预发布。修好了第一次打开时密钥框打不进字、粘贴不进的问题；只换客户端，后台和运行文件不变。 |
| [3.0.0](CHANGELOG.md#300---2026-12-10) | 2026-12-10 | 预发布。不用再装 Git、uv、Ollama、7-Zip：装好安装包，第一次打开自动准备；只填一把 DeepSeek 密钥就能聊天、联网搜索和整理记忆；新的记忆系统、设置窗口、自动更新。 |
| [2.2.0](CHANGELOG.md#220---2026-11-01) | 2026-11-01 | 加入 67 张 Live Mode 游戏场景背景和默认关闭的 Anthropic／OpenAI 官方通道，减少每轮模型调用，QQ 回复改成短句；客户端界面沿用上一版。 |
| [2.1.3](CHANGELOG.md#213---2026-10-26) | 2026-10-26 | 修复新建聊天后的当天记忆、重复追问、时间标记外露和视频中断处理；客户端界面沿用上一版。 |
| [2.1.2](CHANGELOG.md#212---2026-10-20) | 2026-10-20 | 改进旧事日期判断、资料库查找与读取反馈、重复回复和对话打断处理；修正客户端版本显示。 |
| [2.1.1](CHANGELOG.md#211---2026-09-30) | 2026-09-30 | 修复旧版升级失败和大量误报选择框，改善设置保留、更新下载、周记月记与长期记忆。 |

[查看完整更新日志](CHANGELOG.md) · [下载 3.3.0（魔搭）](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop) · [下载 3.3.0（GitHub）](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0) · [2.x 用户请看这里](#upgrade)

<a id="requirements"></a>
### 建议配置

| | 最低 | 推荐 |
|---|---|---|
| 系统 | Windows 10/11 64 位 | 同左 |
| 硬盘 | 空出 20 GB | 空出 30 GB |
| 内存 | 16 GB | 32 GB |
| 显卡 | 不需要 | NVIDIA 4 GB 以上（装显卡版语音，说话快约 3 倍） |
| 网络 | 第一次打开要下载约 5 GB；聊天要能连上 DeepSeek | 同左 |

处理器没有硬性要求，越快她开口前等得越短。

<a id="prepare"></a>
### 1. 下载和安装

3.3.0 只有 Windows 10/11 64 位的安装包，大小约 0.4 GB。两个下载地址内容一样，国内一般魔搭更快：

- 魔搭：<https://www.modelscope.cn/models/MoneShizuka/rinne-desktop>，下载 `open-llm-vtuber-3.3.0-setup.exe`。
- GitHub：<https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0>。

双击安装即可，不需要先装别的软件。安装包没有做代码签名，Windows 可能弹出“已保护你的电脑”：点“更多信息”，再点“仍要运行”。

<a id="daily-start"></a>
### 2. 第一次打开

第一次打开会请你选一个放凛祢文件的位置（路径越短越好，**最长 63 个字符**，建议放在盘符根目录下，如 `D:\Rinne`；不要放在桌面、下载、文档或网盘同步文件夹里）。选好后程序自己下载并核对运行文件：

- 先下约 3.5 GB：Python 环境、凛祢的声音、语音识别、搜索工具和默认的夏季校服；
- 之后在后台再下约 1.6 GB：记忆检索模型和另外 4 套衣服；
- 全部装好后，你选的位置里约占 13 GB（下载过程中还要临时多占一些），请至少留出 20 GB 空闲。选盘符根目录或已经有别的东西的文件夹时，程序会在里面建一个 `RinneEden` 文件夹。

主下载源是魔搭，慢了或不可用会自动换成备用来源（GitHub 等）；中途断了，重新打开会接着下。下好之后你会看到一个提示：还差一把 DeepSeek 密钥。

<a id="keys"></a>
### 3. 填 DeepSeek 密钥

打开「设置 › 模型密钥」，填入自己的 DeepSeek 密钥，可以先点「测试」，再点「保存」。没有密钥的话，去 <https://platform.deepseek.com/api_keys> 注册并创建一把（要先充一点钱）。

这一把密钥管聊天、翻译、记忆整理和联网搜索，按用量计费：日记、记忆整理这些后台的活每天大约几毛钱，聊天按聊多少另算；设置里能看今天花了多少，也能设每天的提醒线，到了会提醒你，不会替你拦下。

保存后，按提示重启凛祢，密钥才会生效。

### 4. 能做什么

下面的默认值和位置都来自 3.3.0 的设置窗口和 `conf.yaml`。

- **聊天**：默认用 DeepSeek，聊天时关思考，回得快也省钱。
- **说话和声音**：点输入栏的麦克风说话，或按 F8 开始、再按 F8 提交；识别和凛祢的声音都在你自己的电脑上运行，第一次打开时自动下载。
- **桌宠和窗口**：托盘菜单里切「桌宠模式」和「窗口模式」（窗口模式有游戏样式的对话框和 67 张游戏场景背景，也能选自己的图）。
- **换装**：「设置 › 形象场景」里有 9 套衣服，5 套游戏服装、4 套作者自制（睡衣、棉服、水手服、泳装）；她说完话才会换。
- **联网搜索**：她需要时会上网搜，走 DeepSeek 的搜索接口（用同一把密钥，按次收一点钱）；「设置 › 模型密钥」里有开关，默认开。
- **日记和记忆**：每次启动先为前一天写日记初稿，你在启动窗口确认或修改后才进入记忆；之后每天更新「个人背景」、整理「事件」，日记确认后在后台补写周记和月记；聊天时按需找旧事。这些都能在「设置 › 记忆」里看和改，用的都是同一把 DeepSeek 密钥。
- **相册和文件**：「设置 › 相册文件」管理她收到和保存的照片、视频和文件，她需要时能翻找。
- **自定义指令**：「设置 › 记忆 › 自定义指令」写你希望她始终遵循的规则，不保证一定遵守。
- **今日花费**：客户端显示今天花了多少，鼠标放上去能看到花在哪些功能上，可以设每天的提醒线。
- **看图、看屏幕、看视频、陪看**：输入栏有摄像头和屏幕共享按钮；看视频和陪看需要你自己的 Gemini 密钥，陪看还要装 PotPlayer。
- **QQ 聊天**：可选，用官方 QQ Bot 或 NapCat 接个人小号，见 [QQ 说明](public_docs/QQ_SETUP.md)，不在安装包里。

### 5. 进阶设置 （可选）

「设置 › 模型密钥 › 高级」里可以：

- **换聊天服务**：中转站（任何 OpenAI 兼容服务，填地址、模型和密钥），或者 Anthropic、OpenAI、Google 官方。官方通道默认关。Google 的密钥和型号直接在窗口里填；Anthropic 和 OpenAI 的密钥只从 Windows 用户环境变量 `RINNE_OFFICIAL_ANTHROPIC_KEY`、`RINNE_OPENAI_API_KEY` 读取，窗口里只显示“已填”还是“未填”，不能在那里输入。
- **记忆系统模型**：日记、个人背景、每日事件可以各自换模型。
- **博查搜索**：可选，在 `conf.yaml` 里填博查密钥才会用。博查是以前 Deepseek 还没有搜索 API 的时候用的，现在已经弃用，只是曾经的功能保存了下来。

看视频和陪看在「设置 › 视频陪看」里：填 Gemini 密钥、地址和模型，再打开开关。

想让凛祢陪你听歌，也在这一页打开「陪听」，同样用这个 Gemini 密钥。

修改 `conf.yaml` 要保存并重启凛祢才生效。`conf.yaml` 在你选的位置里的 `data` 文件夹中。

想把凛祢搬到别的盘，用「设置 › 通用 › 高级 › 换位置」。搬完后旧资料会在原来的位置留一份，确认没问题后可以自己删。

<a id="voice"></a>
### 6. 让语音用显卡 （显卡充足时可选）

默认用 CPU 合成语音，没有显卡也能用，只是慢一些。有 NVIDIA 显卡、空闲显存 2 GB 以上时可以改用显卡。在作者的 RTX 4060 笔记本上实测：约 3 秒的一句话，CPU 要约 3.8 秒、显卡约 1.3 秒；约 10 秒的话，CPU 约 12 秒、显卡约 4 秒；多占约 1.9 GB 显存。

下面用 `D:\Rinne` 代表你选的位置：

1. 退出凛祢（托盘菜单里点「退出」）。
2. 在 PowerShell 里运行下面这一行。要下载约 2.6 GB，网络不好中断了就再运行一次：

   ```powershell
   D:\Rinne\runtime\voice\runtime\python.exe -m pip install --no-deps --timeout 600 torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.0+cu118 --index-url https://download.pytorch.org/whl/cu118
   ```

3. 用记事本打开 `D:\Rinne\runtime\voice\GPT_SoVITS\configs\tts_infer.yaml`，把最上面 `custom:` 下面的 `device: cpu` 改成 `device: cuda`，`is_half: false` 改成 `is_half: true`，保存。
4. 重新打开凛祢。

想改回 CPU，把第 3 步的两行改回原样。以后某次更新如果重新下载了语音包，要再做一遍。

### 7. 开发者和排错

- 「设置 › 通用 › 高级」里打开「开发者选项」，会出现「打开后台窗口」，点它弹出一个命令窗口，实时显示后台的输出；关掉它不影响凛祢。
- 日志：后台日志在你选的位置的 `data\logs\` 下，客户端日志在 `data\logs\client\` 下，首次安装日志在 `%APPDATA%\open-llm-vtuber\logs\first-run.log`。

<a id="upgrade"></a>
### 8. 2.x 老用户

按第 1 节下载安装新版，第一次打开时点「选择旧版文件夹」，选原来的凛祢文件夹，聊天、日记、记忆就搬过来了；之后也能从「设置 › 记忆」或「设置 › 通用 › 高级 › 从旧版导入」开始。

<a id="faq"></a>
### 9. 常见问题

- **下载很慢或失败**：程序会自动换来源；还不行就重新打开接着下，或者开代理后再试。
- **杀毒软件报毒**：安装包没有签名，个别杀毒软件会拦；可以核对 SHA-256（写在魔搭 `rinne-desktop` 页的 `rinne-update.json` 里），确认无误后放行。
- **显存不够**：默认用 CPU 说话，不占显存；改用显卡后显存不够时改回 CPU。
- **怎么卸载**：用 Windows 的“设置 › 应用”卸载程序。你选的位置里的运行文件（约 13 GB）和聊天、日记、记忆都会留下。不要了，到那个位置删掉 `runtime`、`downloads`、`updates` 三个文件夹；`data` 里是你的聊天和记忆，想清楚再删。
- **数据放在哪**：你第一次打开时选的位置下的 `data` 文件夹。
- **怎么反馈**：在 [Issues](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne/issues) 里写，说清楚版本、做了什么、看到什么。

### 10. 从源码运行

想自己改代码的话：

```text
git clone --recurse-submodules https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne.git
cd Open-LLM-VTuber-Rinne
uv sync
uv run run_server.py
```

桌面客户端的源码在[前端仓库](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend)的 `source` 文件夹里，开发方法见它的 README。项目的更多说明在 `public_docs`。

<a id="license"></a>
### 11. 许可和致谢

- 项目代码按 [MIT](LICENSE.txt) 授权；桌面客户端按 [Open-LLM-VTuber License 1.0](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/blob/main/LICENSE)（Apache-2.0 加附加条件）授权。
- 作者自制的 4 套服装按 [CC BY-NC 4.0](assets/rinne-original-outfits/LICENSE.md) 授权，商业使用需另行获得作者许可。
- 游戏服装的运行资源由游戏《DATE A LIVE Rio Reincarnation》的立绘数据转换而来，权利属于原权利人，仅供个人学习和非商业使用，与官方无关。
- 凛祢的声音是爱好者训练的声线，仅供个人学习和非商业使用，不得用来冒充真人或他人、伪造录音、诈骗、骚扰或误导他人，详见魔搭 `rinne-voice` 页。
- Live2D 样本模型按 [Live2D 的许可](LICENSE-Live2D.txt)；界面字体是霞鹜文楷屏幕阅读版（SIL OFL 1.1）。
- 项目基于 [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber)，语音合成用 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)，语音识别用 sherpa-onnx 的 SenseVoice。

<a id="support"></a>
## 支持开发者

如果你喜欢凛祢，可以用微信扫一扫，请开发者喝杯奶茶。

<img src="docs/images/wechat-reward.jpg" alt="微信赞赏码" width="256">

作者：<img src="docs/images/avatar-moneshizuka.png" alt="" width="26" height="26" align="middle"> MoneShizuka（いざよい_みく）、<img src="docs/images/avatar-claude.png" alt="" width="26" height="26" align="middle"> Claude（Anthropic）、<img src="docs/images/avatar-codex.png" alt="" width="26" height="26" align="middle"> Codex（OpenAI）<br>
<sub>头像图：@hhxk233（Claude、Codex）、@date_a_sketch（MoneShizuka）</sub>
