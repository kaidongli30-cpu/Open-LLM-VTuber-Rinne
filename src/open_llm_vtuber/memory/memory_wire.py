"""Translate memory protocol labels at the model boundary, keeping stored values stable."""

from ..reply_language import normalize_reply_language

_DIARY = {
    "这一天": ("day_overview", "一日の概要"),
    "事件": ("events", "出来事"),
    "标题": ("title", "題名"),
    "时间": ("time", "時刻"),
    "消息范围": ("message_range", "発言の範囲"),
    "起因": ("cause", "きっかけ"),
    "经过": ("sequence", "経過"),
    "凛祢的心情": ("rinne_feelings", "凜祢の気持ち"),
    "结果": ("outcome", "結末"),
    "约定和打算": ("agreements_and_plans", "約束と予定"),
    "消息": ("message", "発言"),
    "做了什么": ("what_happened", "したこと"),
    "原话片段": ("exact_excerpt", "原文の抜粋"),
    "原话": ("exact_quote", "発言の原文"),
    "谁": ("speaker", "話者"),
    "对方怎么回应": ("reply", "相手の返答"),
    "结论": ("conclusion", "結論"),
    "数字": ("numbers", "数値"),
    "原话里的写法": ("notation_in_source", "原文の表記"),
    "指什么": ("meaning", "意味"),
    "拿不准": ("uncertainties", "不確かな点"),
    "问题": ("problems", "問題点"),
    "原句": ("original_sentence", "元の文"),
    "错在哪": ("problem", "誤り"),
    "依据": ("evidence", "根拠"),
    "改成": ("replacement", "修正後の文"),
}

_LABELS = {
    "kind": {
        "底线": ("hard_boundary", "厳守事項"),
        "约定": ("agreement", "約束"),
        "长久": ("enduring", "長期"),
        "现状": ("current", "現状"),
        "一次": ("one_off", "一度限り"),
        "大日子": ("milestone", "節目"),
        "大意": ("gist", "大意"),
        "大事难关": ("major_event_or_hardship", "大きな出来事や苦難"),
        "心里话": ("heartfelt_talk", "本音の話"),
        "出门心意": ("special_outing", "特別なお出かけ"),
        "亲密": ("intimacy", "親密な時間"),
        "小事": ("minor_occurrence", "小さな出来事"),
        "门": ("diary_link", "扉"),
    },
    "stage": {"一周": ("one_week", "一週間"), "三个月": ("three_months", "三か月"), "半年": ("six_months", "半年")},
    "mode": {"近": ("recent", "直近"), "中": ("intermediate", "中期"), "远": ("older", "過去")},
    "type": {
        "事件": ("Event", "出来事"),
        "瞬间": ("Moment", "瞬間"),
        "一句": ("one_sentence", "一文"),
        "门名": ("doorway_name", "扉名"),
        "门": ("diary_link", "扉"),
    },
}


def _mapping(entries, language, *, decode=False):
    if decode:
        return {label: key for key, labels in entries.items() for label in labels}
    index = {"en": 0, "ja": 1}.get(normalize_reply_language(language))
    return {key: labels[index] for key, labels in entries.items()} if index is not None else {}


def diary_fields(value, language, *, decode=False):
    if normalize_reply_language(language) == "zh":
        return value
    names = _mapping(_DIARY, language, decode=decode)

    def visit(item):
        if isinstance(item, list):
            return [visit(child) for child in item]
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                normalized = names.get(key, key)
                if normalized in result:
                    raise ValueError("duplicate diary field")
                result[normalized] = visit(child)
            return result
        return item

    return visit(value)


def wire_label(field, value, language, *, decode=False):
    if not isinstance(value, str) or normalize_reply_language(language) == "zh":
        return value
    return _mapping(_LABELS.get(field, {}), language, decode=decode).get(value, value)


def wire_values(value, language, *, decode=False):
    """Translate structured value slots, without touching text, quotations or names."""
    if normalize_reply_language(language) == "zh":
        return value
    if isinstance(value, list):
        return [wire_values(item, language, decode=decode) for item in value]
    if isinstance(value, dict):
        return {
            key: wire_values(wire_label(key, item, language, decode=decode), language, decode=decode)
            for key, item in value.items()
        }
    return value


def wire_schema(definition, language):
    """Translate enums/consts in the schema sent to the model."""
    if normalize_reply_language(language) == "zh":
        return definition

    def visit(node, field=None):
        if isinstance(node, list):
            return [visit(item, field) for item in node]
        if not isinstance(node, dict):
            return node
        result = {}
        for key, value in node.items():
            if key == "properties":
                result[key] = {name: visit(item, name) for name, item in value.items()}
            elif key == "enum":
                result[key] = [wire_label(field, option, language) for option in value]
            elif key == "const":
                result[key] = wire_label(field, value, language)
            else:
                result[key] = visit(value, field)
        return result

    return visit(definition)




def v1_ledger_subjects(packet, language, *, decode=False):
    """Project a legacy v1 statement's subject without changing source evidence."""
    prefix = {"en": "The user ", "ja": "ユーザー"}.get(normalize_reply_language(language))
    if prefix is None:
        return packet
    source, target = (prefix, "用户") if decode else ("用户", prefix)

    def visit(item):
        if isinstance(item, list):
            return [visit(child) for child in item]
        if not isinstance(item, dict):
            return item
        return {
            key: target + value[len(source):].lstrip()
            if key == "statement" and isinstance(value, str) and value.startswith(source)
            else visit(value)
            for key, value in item.items()
        }

    return visit(packet)
