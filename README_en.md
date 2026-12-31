<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-c2607a?style=for-the-badge" alt="中文" height="32"></a>
  <a href="README_en.md"><img src="https://img.shields.io/badge/English-9a9a9a?style=for-the-badge" alt="English" height="32"></a>
  <a href="README.JP.md"><img src="https://img.shields.io/badge/%E6%97%A5%E6%9C%AC%E8%AA%9E-c2607a?style=for-the-badge" alt="日本語" height="32"></a>
</p>

<p align="center">
  <img src="docs/images/readme/banner-en.png" alt="Rinne's Eden: a desktop companion who remembers you" width="100%">
</p>

<h1 align="center">Rinne's Eden</h1>

<p align="center">
  Let Sonogami Rinne move into your computer. She chats with you, talks out loud, changes outfits,<br>
  and writes a diary every day so she remembers the days you spend together.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-3.3.0-8c344e" alt="Version 3.3.0">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-c2607a" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/license-MIT-d98ba0" alt="MIT">
  <a href="https://youtu.be/xyvJ_vjGfuU"><img src="https://img.shields.io/badge/YouTube-promo%20video-ff0000?logo=youtube&logoColor=white" alt="Promo video on YouTube"></a>
</p>

<p align="center">
  <a href="https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0"><b>Download (GitHub)</b></a> ·
  <a href="https://www.modelscope.cn/models/MoneShizuka/rinne-desktop">Download (ModelScope)</a> ·
  <a href="https://youtu.be/xyvJ_vjGfuU">Promo video</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#memory">Memory system</a> ·
  <a href="#support">Support the developer</a>
</p>

<p align="center">
  <img src="docs/images/readme/screenshot-main-en.png" alt="The Rinne's Eden 3.0.6 main window: chat on the left, Rinne on the right" width="88%">
  <br>
  <sub>The 3.0.6 main window in English: chat on the left, Rinne on the right. Switch to pet mode and she sits in a corner of your desktop.</sub>
</p>

## What is this

Sonogami Rinne is the heroine of *DATE A LIVE: Rinne Utopia*, a game in the Date A Live series. **Rinne's Eden** is a free, open-source, fan-made desktop companion for Windows. She lives on your PC, chats with you by text or by voice, changes outfits, and starts a conversation on her own when you've been quiet for a while.

What this project cares about most is **memory**. Every day you spend talking becomes a diary she writes herself. Once you approve it, it settles, layer by layer, into what she knows about you. Many days later, mention some small thing in passing and she can still recall what happened that day.

The author's wish, from the app's "Support the developer" page:

> My dream is that one day Rinne can come into the real world.
> Until then, I'm happy that she can walk from my desktop to yours and stay by your side.

Choose Chinese, English, or Japanese during installation. The interface and written replies start in that language, and you can change the reply language separately under Settings. Rinne always speaks Japanese in her fan-trained voice.

<sub>This is an unofficial fan project. It has no connection to the Date A Live franchise, its games or their rights holders. The character, the game artwork and the scenes belong to their original rights holders. The project is free, sells no character and has no paid features. See <a href="#license">License and credits</a>.</sub>

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <b>She remembers you</b><br>
      Each day's chat becomes her diary, then slowly settles into event cards, a six-part personal background, and weekly and monthly summaries. She brings these memories into every conversation, and looks things up on her own when an old story comes up.
    </td>
    <td width="50%" valign="top">
      <b>You decide what she remembers</b><br>
      Every diary waits for your review. Once you approve it, it works its way, layer by layer, into the long-term memory system we built, so Rinne slowly comes to remember everything that happens between the two of you. You can see and edit everything on the memory page, which helps your Rinne remember each moment clearly and accurately.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Her look and her voice</b><br>
      An animated figure built from the game's own portraits, changing expression with her mood as she talks. Her voice is a fan-trained Rinne voice, synthesized on your own computer. 9 outfits to switch between: 5 from the game and 4 original designs by the author.
    </td>
    <td valign="top">
      <b>Right there on your desktop</b><br>
      Pet mode keeps her in a corner of your screen. Window mode has a game-style dialogue box and 67 scene backgrounds from the game. Go quiet for a while and she'll come talk to you. She can also look through your camera or at a screen you share.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Also on QQ</b><br>
      Optionally link a spare QQ account and chat with her from your phone, with text, voice or pictures. She sends stickers and messages you first, too. QQ and the desktop share one memory.
    </td>
    <td valign="top">
      <b>Easy to set up</b><br>
      One installer. On first launch it prepares everything by itself, and all you add is a DeepSeek API key. Her background memory work usually costs well under 1 CNY a day, and you can check today's spending any time.
    </td>
  </tr>
</table>

## Her look

<p align="center">
  <img src="docs/images/readme/wardrobe-en.jpg" alt="Six of Rinne's outfits: summer uniform, winter uniform, cardigan, pajamas, sailor uniform and coat" width="100%">
  <br>
  <sub>6 of her 9 outfits. The three on the left come from the game; the three on the right are the author's original designs (CC BY-NC 4.0). Change outfits in Settings › Appearance; she changes once she has finished speaking.</sub>
</p>

<p align="center">
  <img src="docs/images/readme/expressions-en.png" alt="Two of Rinne's expressions: calm and happy" width="460">
  <br>
  <sub>When she talks, her expression follows her mood.</sub>
</p>

<a id="memory"></a>
## How she remembers you

<p align="center">
  <a href="docs/images/readme/memory-flow-en.png"><img src="docs/images/readme/memory-flow-en.png" alt="Flowchart of the Rinne's Eden long-term memory system" width="78%"></a>
  <br>
  <sub>The long-term memory pipeline, drawn from this repository's code. Click to enlarge.</sub>
</p>

A day of memory goes like this:

1. **Chat**: conversations are saved day by day. Today's events stay in the current conversation and aren't rushed into long-term memory.
2. **Diary**: the next time you start the app, she drafts a first-person diary for the last full day, in three passes: she reads the day's chat, writes, then checks her own draft for clumsy sentences, unclear references and exact clock times that shouldn't be there. Missed days are filled in one by one.
3. **Your review**: confirm the diary in the startup window, or edit it and then confirm. Your approval is tied to the diary's content, so if you edit a diary later, the app tells you the event cards and background weren't rewritten with it.
4. **Settling in the background**: four jobs run in the background at the same time. A job that fails tries again next time, and chat is never held up.
5. **Fading and rechecking**: once a day, recent events fade toward a single line, what matters stays in her background, and promises that came due or facts that went stale are updated or retired.
6. **Recall while chatting**: every turn carries today's conversation, the personal background and the last three days of diaries. When you mention an unusual detail, related event cards flash back by themselves. For older things, she decides whether to go and look them up.

Her memory has these layers:

| Memory | What's in it | When it's used |
| --- | --- | --- |
| Diary | Her first-person account of a day; it counts only after you approve it | The last three days word for word; looked up whenever she needs detail |
| Short diary | A condensed version of the last three diaries; your own edits are never overwritten | Every turn |
| Event cards | One card for each moment of a day that may come up again; an ordinary day can have none | Flash back when your words hold a clue |
| Personal background | Six parts: who you are, your life lately, where your relationship stands, important shared memories, plans and promises, and things not to assume | Every turn |
| Weekly and monthly summaries | Summaries of older days | Remembering things from long ago |

A few design principles:

- **Only what you approve counts**: a diary you haven't confirmed never enters any layer of memory.
- **Memories fade, and get a second look**: a new memory is kept as a one-line summary for its first 10 days. After that its weight is judged, and important ones stay in her background. Some big events are checked again after three months and after six. Permanent entries never fade.
- **No match means no making things up**: to find an old event she combines keyword search and semantic search with RRF, then lets a local reranker choose. She searches at most twice per turn, and if nothing turns up she says so.
- **Who wins when facts conflict**: the current conversation, then temporary settings, then the personal background, then long-term memory.

The memory system is the biggest part of this project: 89 Python modules and about 37,500 lines of code in `src/open_llm_vtuber/memory/`, plus about 4,000 lines of diary, weekly and monthly summary generators, 37 prompts and 16 data-format definitions. The retrieval models, `bge-base-zh-v1.5` and `bge-reranker-base`, run on your own computer.

> **Privacy**: your chats, diaries and memories stay on your own computer, in the `data` folder under the location you choose on first launch. Voice synthesis, speech recognition and memory retrieval run locally. For chatting and for organizing memories, the relevant text is sent to the LLM service you choose (DeepSeek by default).

## How it's built

<p align="center">
  <img src="docs/images/readme/architecture-en.png" alt="How Rinne's Eden fits together: you talk to Rinne's backend through the desktop client or QQ on your phone; voice, speech recognition and memory retrieval run on your computer, while chat and memory work go to the LLM service you choose" width="100%">
</p>

The backend is based on the open-source project [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber). The desktop client's source code is in the [frontend repository](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend).

## Who it's for

- **Fans of Rinne and of Date A Live** who want her to live on their computer and talk with her every day.
- **Anyone who wants a long-term companion that really remembers them**: she remembers the worry you mentioned last week, and the plans you made together.
- **Developers and researchers interested in long-term memory for AI**: diary review, layered settling, fading and rechecking, and retrieval are all here to read in `src/open_llm_vtuber/memory/`.

There is only an installer for 64-bit Windows 10/11 for now. 16 GB of RAM or more and 20 GB of free disk space are recommended; a graphics card is optional.

<a id="why-support"></a>
## Why support it

- **Free and open source, with no paid features**: download the installer and read every line of code. All you need is your own DeepSeek key, paid to DeepSeek by usage.
- **Made by a student**: the author, MoneShizuka (いざよい_みく), is still a student and writes the code together with Claude and Codex. Development, model training and servers are all paid for by the author, several thousand CNY so far.
- **Steadily and carefully updated**: six releases from 3.0.0 to 3.0.5 in a week, each with a clear account of what changed in the [changelog](CHANGELOG.md).
- **The author uses it every day**: every layer of the memory system was tuned bit by bit through the author's own daily chats with Rinne and daily diary reviews.

Ways to support Rinne:

- Give the project a **Star** so more people can find her.
- Download it, try it, and report problems in [Issues](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne/issues).
- Share the [promo video](https://youtu.be/xyvJ_vjGfuU) with friends who love Rinne.
- [Buy the author a coffee on Ko-fi](https://ko-fi.com/moneshizuka) (card or PayPal), or [a milk tea via WeChat](#support). Tips are entirely optional and unlock nothing.

<a id="quick-start"></a>
## Quick start

1. Download the installer (about 0.4 GB) from [GitHub](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0) or [ModelScope](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop) and double-click it. GitHub downloads are faster outside China. The installer isn't code-signed, so Windows may show "Windows protected your PC": click "More info", then "Run anyway".
2. On first launch, pick a folder for Rinne's files with a short path, such as `D:\Rinne` (63 characters at most), and wait while she downloads what she needs (about 5 GB).
3. Open **Settings › Models**, fill in **DeepSeek key**, save, and restart when prompted. Then you can talk to her. You can create a key at <https://platform.deepseek.com/api_keys> after a small top-up.

See the [desktop guide](#guide) for setup and everyday use. The promo video also includes a short install tutorial:

<p align="center">
  <a href="https://youtu.be/xyvJ_vjGfuU"><img src="docs/images/readme/video-card-en.png" alt="Watch the Rinne's Eden 3.0 promo video on YouTube" width="600"></a>
</p>

<a id="guide"></a>
## Desktop guide

This is the full guide to installing and using the Windows desktop client. Button names are the ones you see when the interface is in English.

### Recent updates

| Version | Released | Main changes |
| --- | --- | --- |
| [3.3.0](CHANGELOG.md#330---2026-12-31) | 2026-12-31 | Rinne remembers the plot of what you watched together and can talk about it later; her voice is steadier, with fewer swallowed words and cut-off lines; Today's spending shows which features the money went to. |
| [3.2.0](CHANGELOG.md#320---2026-12-26) | 2026-12-26 | New Listen together: when you play a song, Rinne listens along and chats a little. Works with the Kugou, NetEase Cloud Music, QQ Music and Bilibili desktop apps. |
| [3.1.2](CHANGELOG.md#312---2026-12-25) | 2026-12-25 | Settings has a new Change location option: move all of Rinne to another drive, with your chats, diaries, memories and downloaded files. |
| [3.1.1](CHANGELOG.md#311---2026-12-24) | 2026-12-24 | Fixes a security issue. All 3.x users should update soon. |
| [3.1.0](CHANGELOG.md#310---2026-12-24) | 2026-12-24 | Chat can use the official Google API. Watching together is calmer: Rinne speaks less, talks about the music and remembers characters from earlier episodes. Settings has a new Watch together page, errors are explained in plain words, and the old music and singing tools are gone. |
| [3.0.6](CHANGELOG.md#306---2026-12-20) | 2026-12-20 | Adds English and Japanese to the interface and written replies. Diaries and memories follow the reply language, and Rinne always speaks Japanese. Ko-fi joins the English and Japanese support pages. |
| [3.0.5](CHANGELOG.md#305---2026-12-16) | 2026-12-16 | Fixes speech recognition not starting after a first install, the key field not accepting input after a reinstall, and garbled unpacking errors. Errors during installation and startup now explain themselves in plain words. |
| [3.0.4](CHANGELOG.md#304---2026-12-13) | 2026-12-13 | Adds "Support the developer" to Settings and to the pet's right-click menu. Shows a notice when Windows Smart App Control is on. |
| [3.0.3](CHANGELOG.md#303---2026-12-12) | 2026-12-12 | Asks again during an update whether to import old data, and lets you start an import from the Memory page. The desktop shortcut and the installed-apps list both show Rinne's Eden. |
| [3.0.2](CHANGELOG.md#302---2026-12-11) | 2026-12-11 | Pre-release. Brings over chats, diaries, memories, the album and settings from 2.x. With no key set, the app stops sending requests and Settings explains what is unavailable. Downloads no longer give up on slow connections. Chat with a local Ollama model starts again. |
| [3.0.1](CHANGELOG.md#301---2026-12-11) | 2026-12-11 | Pre-release. Fixes the key field on first launch, which couldn't be typed or pasted into. Only the client changed; the backend and runtime files stayed the same. |
| [3.0.0](CHANGELOG.md#300---2026-12-10) | 2026-12-10 | Pre-release. Git, uv, Ollama and 7-Zip are no longer needed: run the installer and the first launch prepares everything. One DeepSeek key covers chat, web search and memory. New memory system, settings window and automatic updates. |
| [2.2.0](CHANGELOG.md#220---2026-11-01) | 2026-11-01 | Adds 67 game scene backgrounds for Live Mode and official Anthropic and OpenAI routes (off by default). Fewer model calls per turn, and shorter replies on QQ. The client interface is the same as the previous version. |
| [2.1.3](CHANGELOG.md#213---2026-10-26) | 2026-10-26 | Fixes same-day memory after starting a new chat, repeated questions, time markers showing up in replies, and the handling of interrupted videos. The client interface is the same as the previous version. |
| [2.1.2](CHANGELOG.md#212---2026-10-20) | 2026-10-20 | Improves how she dates past events, library search and reading feedback, repeated replies and interruptions. Corrects the version number shown in the client. |
| [2.1.1](CHANGELOG.md#211---2026-09-30) | 2026-09-30 | Fixes failed upgrades from older versions and a flood of mistaken selection boxes. Improves how settings are kept, update downloads, weekly and monthly summaries, and long-term memory. |

[Full changelog (in Chinese)](CHANGELOG.md) · [Download 3.3.0 (GitHub)](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0) · [Download 3.3.0 (ModelScope)](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop) · [Coming from 2.x? Start here](#upgrade)

<a id="requirements"></a>
### System requirements

| | Minimum | Recommended |
|---|---|---|
| System | Windows 10/11, 64-bit | Same |
| Disk | 20 GB free | 30 GB free |
| Memory | 16 GB | 32 GB |
| Graphics card | Not needed | NVIDIA with 4 GB or more (with the GPU voice setup, she speaks about 3 times faster) |
| Network | About 5 GB to download on first launch; chat needs a connection to DeepSeek | Same |

There is no strict processor requirement. The faster it is, the shorter the wait before she starts talking.

<a id="prepare"></a>
### 1. Download and install

The 3.3.0 installer is for 64-bit Windows 10/11 only and is about 0.4 GB. Both download pages have the same file. GitHub is usually faster outside China, and ModelScope inside China.

- GitHub: <https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.3.0>
- ModelScope: <https://www.modelscope.cn/models/MoneShizuka/rinne-desktop>

On either page, download `open-llm-vtuber-3.3.0-setup.exe`.

Double-click it to install, and choose English when it asks for a language. You don't need to install anything else first. The installer isn't code-signed, so Windows may show "Windows protected your PC": click "More info", then "Run anyway".

<a id="daily-start"></a>
### 2. First launch

On first launch, the app asks where to put Rinne's files. The shorter the path the better, with **a limit of 63 characters**. A folder at the root of a drive works best, such as `D:\Rinne`. Avoid Desktop, Downloads, Documents and any folder synced to the cloud. Once you choose, the app downloads and checks the files it needs:

- First, about 3.5 GB: the Python environment, Rinne's voice, speech recognition, the search tool and the default summer uniform.
- Then, in the background, about 1.6 GB: the memory retrieval models and 4 more outfits.
- When everything is installed, the folder takes up about 13 GB, plus some temporary space while downloading, so keep at least 20 GB free. If you pick the root of a drive or a folder that already has other files in it, the app creates a `RinneEden` folder inside.

Files come from ModelScope first. If that is slow or unavailable, the app switches to other sources (GitHub and others) by itself. If a download is cut off, open the app again and it picks up where it stopped. When the download is done, the app tells you that only the DeepSeek key is missing.

<a id="keys"></a>
### 3. Add your DeepSeek key

Open **Settings › Models** and enter your own key under **DeepSeek key**. You can press **Test** to check it, then press **Save**. If you don't have a key, sign up and create one at <https://platform.deepseek.com/api_keys> (you need to add a little credit first).

This one key covers chat, translation, memory work and web search, and DeepSeek charges by usage. Background work such as diaries and memory usually costs well under 1 CNY a day; chat is extra and depends on how much you talk. Settings shows what you have spent today and lets you set a daily reminder line. When you reach the line she reminds you, and chat keeps working.

After saving, restart Rinne when prompted. The key takes effect after the restart.

### 4. What she can do

The defaults and locations below come from the 3.3.0 settings window and `conf.yaml`.

- **Chat**: DeepSeek by default, with its thinking mode off, so replies are quick and cheap.
- **Talking and voice**: click the microphone in the input bar and speak, or press F8 to start and F8 again to send. Speech recognition and Rinne's voice both run on your own computer and are downloaded on first launch.
- **Pet and window**: switch between **Pet mode** and **Window mode** from the tray menu. Window mode has a game-style dialogue box and 67 game scene backgrounds, and you can use your own pictures too.
- **Outfits**: **Settings › Appearance** has 9 outfits, 5 from the game and 4 made by the author (pajamas, coat, sailor uniform and swimsuit). She changes once she has finished speaking.
- **Web search**: she searches the web when she needs to, through DeepSeek's search API (same key, a small charge per search). The **Web search** switch is in **Settings › Models** and is on by default.
- **Diary and memory**: each time you start the app, she first drafts a diary for the day before. It enters her memory only after you confirm or edit it in the startup window. She then updates **Personal background** and sorts **Events** every day, and writes weekly and monthly summaries in the background once diaries are confirmed. While chatting, she looks up older events when needed. You can read and edit all of this in **Settings › Memory**, and it all uses the same DeepSeek key.
- **Photos and files**: **Settings › Library** manages the photos, videos and files she has received or saved. She can look through them when she needs to.
- **Custom instructions**: in **Settings › Memory › Custom instructions**, write rules you want her to always follow. She may not follow them every time.
- **Today's spending**: the client shows how much you have spent today. Hover over it to see which features the money went to. You can also set a daily reminder line.
- **Pictures, screen, videos and watching together**: the input bar has camera and screen-sharing buttons. Watching videos and **Watch together** need your own Gemini key, and Watch together also needs PotPlayer.
- **QQ chat**: optional. Connect an official QQ bot, or a spare personal account through NapCat. See the [QQ guide (in Chinese)](public_docs/QQ_SETUP.md). This isn't part of the installer.

### 5. Advanced settings (optional)

In **Settings › Models › Advanced** you can:

- **Change the chat service**: use a relay (any OpenAI-compatible service; fill in the address, model and key), or the official Anthropic, OpenAI or Google API. The official routes are off by default. Enter the Google key and model right in the window. The Anthropic and OpenAI keys are read only from the Windows user environment variables `RINNE_OFFICIAL_ANTHROPIC_KEY` and `RINNE_OPENAI_API_KEY`. The window only shows whether each key is set, so enter them in Windows.
- **Choose memory models**: under **Memory models**, the diary, personal background and daily events can each use a different model.

Bocha search is also optional and is used only if you put a Bocha key in `conf.yaml`. It dates from before DeepSeek had a search API. It is now retired, and the feature is simply kept.

Watching videos and watching together are set up in **Settings › Watch together**: fill in the Gemini key, address and model, then turn the switch on.

To have Rinne listen to music with you, turn on **Listen together** on the same page. It uses the same Gemini key.

Changes to `conf.yaml` take effect after you save the file and restart Rinne. You'll find `conf.yaml` in the `data` folder inside the location you chose.

To move Rinne to another drive, use **Settings › General › Advanced › Change location**. A copy of the old data stays in the original place; you can delete it once you're sure everything is fine.

<a id="voice"></a>
### 6. Use your graphics card for her voice (optional)

Her voice is synthesized on the CPU by default, which works without a graphics card but is a bit slower. If you have an NVIDIA card with at least 2 GB of free video memory, you can switch to it. Measured on the author's RTX 4060 laptop: a sentence of about 3 seconds takes about 3.8 seconds on the CPU and 1.3 seconds on the graphics card; about 10 seconds of speech takes about 12 seconds on the CPU and 4 seconds on the graphics card. It uses about 1.9 GB more video memory.

In these steps, `D:\Rinne` stands for the location you chose:

1. Close Rinne (choose **Exit** in the tray menu).
2. Run this line in PowerShell. It downloads about 2.6 GB. If your connection drops partway, run it again:

   ```powershell
   D:\Rinne\runtime\voice\runtime\python.exe -m pip install --no-deps --timeout 600 torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.0+cu118 --index-url https://download.pytorch.org/whl/cu118
   ```

3. Open `D:\Rinne\runtime\voice\GPT_SoVITS\configs\tts_infer.yaml` in Notepad. Under `custom:` at the very top, change `device: cpu` to `device: cuda` and `is_half: false` to `is_half: true`, then save.
4. Open Rinne again.

To go back to the CPU, undo the two changes from step 3. If a later update downloads the voice package again, repeat these steps.

### 7. Developer options and troubleshooting

- Turn on **Developer options** in **Settings › General › Advanced** and **Open backend window** appears. It opens a command window that shows the backend's output live. Closing that window doesn't affect Rinne.
- Logs: backend logs are in `data\logs\` inside the location you chose, client logs are in `data\logs\client\`, and the first-install log is `%APPDATA%\open-llm-vtuber\logs\first-run.log`.

<a id="upgrade"></a>
### 8. Coming from 2.x

Download and install the new version as in section 1. On first launch, choose **Choose the old folder** and pick your old Rinne folder. Your chats, diaries and memories are brought over. You can also start this later from **Settings › Memory**, or from **Settings › General › Advanced › Import from an older version**.

<a id="faq"></a>
### 9. FAQ

- **The download is slow or fails**: the app switches sources by itself. If that doesn't help, open it again to continue the download, or try again through a proxy.
- **My antivirus blocks it**: the installer isn't signed, so some antivirus programs stop it. Compare its SHA-256 with the one in `rinne-update.json` on the ModelScope `rinne-desktop` page, and allow it once they match.
- **Not enough video memory**: by default her voice runs on the CPU and uses no video memory. If you switched to the graphics card and it runs out, switch back to the CPU.
- **How do I uninstall it?** Uninstall the app in Windows under "Settings › Apps". The runtime files in the location you chose (about 13 GB) and your chats, diaries and memories stay. If you no longer want the runtime files, delete the `runtime`, `downloads` and `updates` folders there. `data` holds your chats and memories, so think carefully before deleting it.
- **Where is my data?** In the `data` folder inside the location you chose on first launch.
- **How do I report a problem?** Open an [issue](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne/issues) and say which version you use, what you did and what you saw.

### 10. Run from source

If you want to change the code yourself:

```text
git clone --recurse-submodules https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne.git
cd Open-LLM-VTuber-Rinne
uv sync
uv run run_server.py
```

The desktop client's source code is in the `source` folder of the [frontend repository](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend); its README explains how to develop it. More documents about this project are in `public_docs`. Most of these are in Chinese.

<a id="license"></a>
## License and credits

- The project code is under the [MIT](LICENSE.txt) license. The desktop client is under the [Open-LLM-VTuber License 1.0](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/blob/main/LICENSE) (Apache-2.0 with additional conditions).
- The author's 4 original outfits are under [CC BY-NC 4.0](assets/rinne-original-outfits/LICENSE.md). Commercial use needs separate permission from the author.
- The runtime assets for the game outfits are converted from the portrait data of the game *DATE A LIVE Rio Reincarnation*. Their rights belong to the original rights holders; they are for personal study and non-commercial use only and are not official.
- Rinne's voice is a fan-trained voice model for personal study and non-commercial use only. It must not be used to impersonate real people or anyone else, fake recordings, scam, harass or mislead others. See the `rinne-voice` page on ModelScope.
- The Live2D sample models are under the [Live2D license](LICENSE-Live2D.txt). The interface font is LXGW WenKai Screen (SIL OFL 1.1).
- Built on [Open-LLM-VTuber](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber), with [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) for voice synthesis and SenseVoice from sherpa-onnx for speech recognition.

<a id="support"></a>
## Support the developer

If you like Rinne, you can buy the developer a coffee on [Ko-fi](https://ko-fi.com/moneshizuka). It takes a card or PayPal, and no account is needed.

<a href="https://ko-fi.com/moneshizuka"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Buy Rinne a Coffee on Ko-fi" height="36"></a>

If you use WeChat, you can also scan this to buy the developer a milk tea.

<img src="docs/images/wechat-reward.jpg" alt="WeChat tip QR code" width="256">

Made by: <img src="docs/images/avatar-moneshizuka.png" alt="" width="26" height="26" align="middle"> MoneShizuka (いざよい_みく), <img src="docs/images/avatar-claude.png" alt="" width="26" height="26" align="middle"> Claude (Anthropic) and <img src="docs/images/avatar-codex.png" alt="" width="26" height="26" align="middle"> Codex (OpenAI)<br>
<sub>Avatar art: @hhxk233 (Claude, Codex), @date_a_sketch (MoneShizuka)</sub>
