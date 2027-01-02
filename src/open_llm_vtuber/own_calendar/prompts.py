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

# His usual day, under her calendar on every turn (``routine.routine_text``).
ROUTINE_HEADER = "【用户平常的作息｜只给你自己看】"
ROUTINE_NOTE = "这是你从他最近两周说的话里看出来的，只是大概。他这一轮说的和这里对不上时，以他说的为准。"
ROUTINE_USUAL = "{what}多在{when}"
ROUTINE_LOOSE = "{what}的时间不固定"
ROUTINE_AROUND = "{time}前后"
ROUTINE_SPAN = "{first}到{last}"
ROUTINE_PARTS = ("上午", "下午", "晚上", "后半夜")
ROUTINE_NOW = "按平常，这会儿{what}。"
ROUTINE_NOW_IS = "正是他{what}的时候"
ROUTINE_NOW_PAST = "已经过了他睡觉的时候"

# Asked of the cheap online model once a day, about the day before.
ROUTINE_MARK_PROMPT = """下面是一个人一天里发给恋人的消息，每行是“序号｜时:分｜内容”，圆括号里是他写的动作。
找出他在说自己当时正要去做、正在做或刚做完下面这些事的那几行：
睡觉（夜里要睡了、道晚安）、早饭、午饭、晚饭、夜宵、洗澡、回来（从外面回到住处）。
- 只看他自己、当时的事。说以后的打算、回忆之前的事、泛泛地聊、说对方或别人的，都不算。
- 起床、午睡、洗漱、只是离开一会儿又回到屋里的，都不算。
- 吃东西分不清是哪一顿的不算。
- 一行只标最主要的一件。
每找到一行就输出一行“序号 事情”，事情只能是上面七个词之一，例如“12 晚饭”。一行都没有就只输出“没有”。不要解释。

{lines}"""
