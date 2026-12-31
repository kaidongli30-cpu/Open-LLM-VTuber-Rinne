"""The fixed words around Rinne's own calendar."""

from __future__ import annotations

# One more line on her private scene card (``book.with_calendar_line``).
CARD_CALENDAR_LINE = "记进日历：你自己的日历这一轮要改的地方，只写这一轮新听到的。用户说了哪天要做什么、哪天有什么事（上课、考试、出门、看病、约了人、要交的东西），或者每周固定哪天有什么，就记一笔。某一天的写成“月-日 时:分 做什么”，没说几点就写“月-日 做什么”，连着几天的写成“月-日～月-日 做什么”，知道几点结束就把时间写成“时:分-时:分”；每周固定的写成“每周三 时:分 做什么”。用户说哪件事取消了、不去了，写“划掉 月-日 做什么”；每周固定的以后都没有了，写“划掉 每周三 做什么”；改了时间就先划掉旧的，再写新的。几件用“；”隔开。{days}上面“你自己记的日历”里已经有的不用再写。今天之内的事不用写。只是随口提到、还没定下来的不写。这一轮没有要改的就写“没有”。"
CARD_CALENDAR_DAYS = "写日期前对一下：{days}。"
CARD_CALENDAR_DAYS_ABOVE = "日期照上一行列的那几天对一下。"

# Shown beside the current time on every turn (``book.calendar_text``).
CALENDAR_HEADER = "【你自己记的日历｜只给你自己看】"
CALENDAR_NOTE = "这是你平时听用户说了以后自己记下的，可能有记错的、没更新的。和用户这一轮说的或今天的聊天对不上时，以用户说的为准，并在场景卡片“记进日历”那一行改过来。"
CALENDAR_EMPTY = "现在还是空的，一件事都没记。"
CALENDAR_NOTHING = "没有记着的事"
CALENDAR_WEEKLY_MARK = "（每周）"
CALENDAR_NOW_MARK = "（现在正是这段时间）"
CALENDAR_STALE_MARK = "（很久没提了，可能已经变了）"
CALENDAR_GOOGLE_MARK = "（谷歌）"
CALENDAR_GOOGLE_NOTE = (
    "带“（谷歌）”的是从用户的谷歌日历抄进来的，其余是你听他说的。"
    "抄来的外文名字换成了简称，他平时不是这么叫的，就照他的叫法重记一遍。"
)

# Asked of the small local model once per name, when his calendar is copied in.
SHORT_NAME_PROMPT = """把下面这个课程或会议的名字译成简短的中文，像学生平时口头叫它那样。
- 只留最能认出它的那个词，不超过六个字。
- 学校、机构、实验室、老师的名字和缩写都去掉。
- 例：Linear Algebra → 线性代数；Weekly Team Meeting → 周会；ABC English Course → 英语课。
只回答译好的叫法，不加标点，不解释。

名字：{name}"""
