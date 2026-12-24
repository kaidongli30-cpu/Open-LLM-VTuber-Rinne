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
  <img src="https://img.shields.io/badge/version-3.0.6-8c344e" alt="Version 3.0.6">
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-c2607a" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/license-MIT-d98ba0" alt="MIT">
  <a href="https://youtu.be/xyvJ_vjGfuU"><img src="https://img.shields.io/badge/YouTube-promo%20video-ff0000?logo=youtube&logoColor=white" alt="Promo video on YouTube"></a>
</p>

<p align="center">
  <a href="https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.6"><b>Download (GitHub)</b></a> ·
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
  <sub>6 of her 9 outfits. The three on the left come from the game; the three on the right are the author's original designs (CC BY-NC 4.0). Change outfits in Settings › Appearance & outfits; she changes once she has finished speaking.</sub>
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

1. Download the installer (about 0.4 GB) from [GitHub](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.6) or [ModelScope](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop) and double-click it. GitHub downloads are faster outside China. The installer isn't code-signed, so Windows may show "Windows protected your PC": click "More info", then "Run anyway".
2. On first launch, pick a folder for Rinne's files with a short path, such as `D:\Rinne` (63 characters at most), and wait while she downloads what she needs (about 5 GB).
3. Open **Settings › Models & keys**, fill in **DeepSeek key**, save, and restart when prompted. Then you can talk to her. You can create a key at <https://platform.deepseek.com/api_keys> after a small top-up.

See the [desktop guide](#guide) for setup and everyday use. The promo video also includes a short install tutorial:

<p align="center">
  <a href="https://youtu.be/xyvJ_vjGfuU"><img src="docs/images/readme/video-card-en.png" alt="Watch the Rinne's Eden 3.0 promo video on YouTube" width="600"></a>
</p>

<a id="guide"></a>
## Desktop guide

### Install and set up

- Download `open-llm-vtuber-3.0.6-setup.exe` from [GitHub](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.6) or [ModelScope](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop). GitHub downloads are faster outside China.
- Choose English when the installer asks for a language. On first launch, choose a folder for Rinne's files, such as `D:\Rinne`. The app downloads about 5 GB on first launch, and the initial setup needs about 20 GB of free space.
- Open **Settings › Models & keys**. Enter your **DeepSeek key**, use **Test** to check it, and save. Restart Rinne when prompted.

### Use Rinne

- Switch between **Window mode** and **Pet mode** from the tray menu.
- To change clothes, open **Settings › Appearance & outfits** and select **Choose an outfit**.
- Open **Settings › Memory** for **Personal background**, **Events**, and **Custom instructions**. Use **Photos & files** for photos and files.
- Under **Models & keys**, you can toggle **Web search**. For video, go to **Advanced**, add a key under **Gemini settings**, and turn on **Video understanding**.
- If you have a 2.x installation, select **Choose the old folder** during first launch, or open **General › Advanced › Import from an older version** later.

## Release history

| Version | Date | Highlights |
| --- | --- | --- |
| [3.0.6](CHANGELOG.md#306---2026-12-20) | 2026-12-20 | Adds English and Japanese to the interface and written replies. Diaries and memories follow the reply language, and Rinne always speaks Japanese. Ko-fi joins the English and Japanese support pages. The local-model hint is removed. |

[Full changelog](CHANGELOG.md) · [Download 3.0.6 (GitHub)](https://github.com/kaidongli30-cpu/Open-LLM-VTuber-Rinne-Frontend/releases/tag/rinne-desktop-v3.0.6) · [Download 3.0.6 (ModelScope)](https://www.modelscope.cn/models/MoneShizuka/rinne-desktop)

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
