"""v56 port: only reachable code; prompts/rules retained from MON-139 evidence."""

import json
import re
import time

from .v56_focus import focus

CLASSIFY = """只判断实际附带的这张图片或同一个视频的连续画面，不推测人物姓名、地点和故事。输出JSON：kind为角色插画、真人照片、风景建筑、食物或其他；subject写清楚可见主体；features列最多三项清楚可见的外观或场所。视频要看最后画面，指出最后到达的主要场所。"""
SYSTEM = """给当前一个文件起准确中文短名，6到20字，主体加一个确定特征。准确优先，不编故事。名字不写日期、扩展名、拍摄者、心情、下班等背景猜测。
画面为主，对应本文件的用户说明和前文背景可补地点/用途；旧助手的具体视觉描述可能认错图，不能盖过画面。同消息其他附件不是当前文件。
地名只取提供的背景原文，不能凭建筑外形猜城市或城堡；看不清招牌就不写。食物只写确定食材，不写煎炒烤或盖饭等加工形式。站着不能推成等待/排队；动作只写可见的牵手、张开双臂等，不把准备的行为写成已经完成。
名字描述当前图像，不写聊天双方正在共同做什么，不给未确认的人物添加姓名。对视频先看开头、中间、最后，不能忽略末尾主要场所；无意义的转写不用。至少有一个主体和特征，不要只写图片、照片、视频或一个人名。
不从发送时间、室内灯光或其他经历猜拍摄时刻或季节；可保留图像直接呈现的自然现象与用户明确针对本文件给出的内容标签。只输出JSON：{"name":"中文短名"}。"""
PROFILE = """【已知角色背景，仅用于身份匹配】园神凛祢是用户的AI伴侣，常见形象为粉色短发、棕色眼睛、侧边编发，衣服会变化。用户正在展示她本人立绘、衣服或CG，且人物外貌吻合时，名字直接用“凛祢”，不用“粉色短发少女”等泛称。其他发色、不同人物不能硬套成凛祢；角色背景不证明具体动作、地点或故事。"""
SCHEMA_A = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["角色插画", "真人照片", "风景建筑", "食物", "其他"],
        },
        "subject": {"type": "string"},
        "features": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["kind", "subject", "features"],
    "additionalProperties": False,
}
SCHEMA_B = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "minLength": 4,
            "maxLength": 24,
            "pattern": r'^[^\\/:*?"<>|\r\n]{4,24}$',
        }
    },
    "required": ["name"],
    "additionalProperties": False,
}


def no_history_focus(x):
    return {
        "target_message": "",
        "target_position": None,
        "attachments_in_message": 0,
        "before_user": [],
        "after_user": [],
        "unverified_old_reply": [],
        "prior_background_reply": [],
        "history_unavailable": True,
    }, "【当前目标】" + (
        "一张照片" if x["kind"] == "image" else "一段视频"
    ) + "。只命名实际附带的当前画面，不命名整段聊天。\n【用户发送本文件时的话】\n"


async def perceive(x, history, prepared, artifacts, call):
    sid = x["id"]
    paths = [prepared.image] if x["kind"] == "image" else [prepared.contact_image]
    tile = prepared.contact_image

    def dump(key, value):
        artifacts[str(key)] = value

    error = None
    start = time.monotonic()
    a = {}
    name = "（没起出来）"
    profile = False
    special = None
    confirmed_identity = None
    try:
        if x["kind"] == "video":
            classpaths = [tile]
            aprompt = "这是同一视频从左到右、从上到下的顺序抽帧。请概括主要场景及末段到达处，不把最后一个局部当作整段唯一内容。区分镜头移动与对象运动，缺少证据时不补动作。"
        else:
            classpaths = paths
            aprompt = "判断这张图片的可见内容。"
        a, _ = await call(sid, "visual", CLASSIFY, aprompt, classpaths, SCHEMA_A)
        assert a["kind"] in SCHEMA_A["properties"]["kind"]["enum"]
        assert isinstance(a["subject"], str) and isinstance(a["features"], list)
        profile = x["kind"] == "image" and a["kind"] == "角色插画"
        meta, prompt = focus(x, history) if history is not None else no_history_focus(x)
        dump("focus.json", meta)
        special = None
        namesystem = SYSTEM
        people_count = 0
        confirmed_identity = None
        if profile:
            prompt = prompt.split("【旧助手回复，未经核实；与画面冲突就忽略】", 1)[0]
            prompt += "\n【本文件实际初步观察，仍须以图像核对】" + json.dumps(
                a, ensure_ascii=False
            )
            namesystem += "\n物品须区分图案载体与画中人物，无法确认物品细类时用宽称。单张照片只写当前静态，不推测取放方向。不能将另一人物的动作、状态或关系安到已确认人物身上。"
            charsystem = (
                "只判断当前角色是否符合已知人物身份。"
                + PROFILE
                + " 只输出JSON：identity取凛祢或其他人物；不要写人物介绍或描述。"
            )
            cs = {
                "type": "object",
                "properties": {
                    "identity": {"type": "string", "enum": ["凛祢", "其他人物"]}
                },
                "required": ["identity"],
                "additionalProperties": False,
            }
            chosen, _ = await call(sid, "identity", charsystem, prompt, paths, cs)
            dump("identity.json", chosen)
            confirmed_identity = chosen["identity"]
            if confirmed_identity == "凛祢":
                namesystem += "\n【本图身份已单独核对】当前人物为凛祢，名字必须包含“凛祢”，再加一项当前可见的动作或衣服特征；不必重复头发、眼睛等外貌资料。"
            else:
                namesystem += "\n【本图身份已单独核对】当前是其他人物，禁止叫凛祢，只写实际可见的人物外观或画面。"
        if confirmed_identity == "凛祢":
            ds = {
                "type": "object",
                "properties": {
                    "noun": {"type": "string", "minLength": 2, "maxLength": 12},
                    "color": {"type": "string", "maxLength": 4},
                },
                "required": ["noun", "color"],
                "additionalProperties": False,
            }
            detail_system = "只识别已确认角色本人的一件主要衣物；若角色印在实物上，识别该物品载体，不写持有者衣服。noun必须填物品名词，不能只填颜色；color单独填可确认颜色，不清楚则空。不写人名、外貌、配饰、动作、位置、病情、关系、故事或列举。只返回noun和color。"
            for detail_attempt in range(2):
                detail, _ = await call(
                    sid,
                    "character-object-" + str(detail_attempt),
                    detail_system,
                    "目标身份已确认：凛祢，粉色短发、侧边编发。只以附图核对她本人的主要衣物或印有她的物品载体。",
                    paths,
                    ds,
                )
                noun = re.sub(r"\s+", "", detail["noun"])
                color = re.sub(r"\s+", "", detail["color"])
                unsupported = (
                    bool(
                        re.search(
                            r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友|持|拿|取|塞|凛祢|[，,、；;。]",
                            noun,
                        )
                    )
                    or not noun
                    or noun == color
                )
                if not unsupported:
                    break
                detail_system += " 上一次没有给出允许的物品名词，这次只填一件衣物或物品载体及其颜色。"
            assert not unsupported
            name = "凛祢" + (color if color and color not in noun else "") + noun
            special = "character-visible-object"
        elif a["kind"] == "食物" and meta["target_message"].strip():
            special = "food"
            foodsystem = '只从用户原文抽取肯定指称当前餐食实际包含的食材名；排除否定、猜测、想做但未做、其他餐食的食材。每项必须是原文中连续出现的名词片段，不添字，不推测烹饪方式、菜名或谁做的。没有明确食材则返回空列表。输出JSON：{"ingredients":["原文中的食材"]}。'
            fs = {
                "type": "object",
                "properties": {
                    "ingredients": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 3,
                    }
                },
                "required": ["ingredients"],
                "additionalProperties": False,
            }
            food, _ = await call(
                sid, "ingredients", foodsystem, meta["target_message"], [], fs
            )
            ingredients = food["ingredients"]
            assert all(v and v in meta["target_message"] for v in ingredients)
            if not ingredients:
                ds = {
                    "type": "object",
                    "properties": {"dish": {"type": "string", "maxLength": 20}},
                    "required": ["dish"],
                    "additionalProperties": False,
                }
                dish, _ = await call(
                    sid,
                    "explicit-dish",
                    "只摘取用户原文明说已经做好的、属于当前餐食的完整菜名。必须逐字复制一个连续片段，不改写、不添字。排除其他餐次、未做的计划与猜测；没有则空。只输出dish。",
                    meta["target_message"],
                    [],
                    ds,
                )
                if dish["dish"]:
                    assert dish["dish"] in meta["target_message"]
                    ingredients = [dish["dish"]]
                    food = {"ingredients": ingredients, "literal_dish": True}
            dump("ingredients.json", food)
            if ingredients:
                name = "与".join(dict.fromkeys(ingredients))
                if len(name) < 4:
                    name = "餐食·" + name
            else:
                special = None
        if not profile:
            prompt += "\n【身份约束】当前没有确认人物身份。禁止在名字中加入凛祢、用户或老婆；只描述画面中的场所和主体，不推测人物的活动、人数、身份或关系。风景建筑优先写场所和物体，省略偶然入镜路人的动作。"
        if x["kind"] == "video":
            paths = [tile]
            prompt += (
                "\n【同一视频的顺序抽帧】所附一张图包含两行四列画面，从左到右、从上到下按时间顺序；右下角为接近结束的画面。抽帧少于8张时重复相邻帧补齐，没有增加别的视频。请命名原视频内容，不要叫拼图。\n【整段顺序画面的初步观察，仍需以实际图片核对】"
                + json.dumps(a, ensure_ascii=False)
                + "\n【声音自动转写】"
                + prepared.transcript
            )
        for attempt in range(0 if special else 2):
            data, _ = await call(
                sid, f"name-{attempt}", namesystem, prompt, paths, SCHEMA_B
            )
            name = data["name"]
            assert isinstance(name, str) and 4 <= len(name) <= 24
            assert not re.search(r'[\\/:*?"<>|]', name)
            violation = []
            if (
                profile
                and x["kind"] == "image"
                and any(
                    w not in meta["target_message"]
                    for w in re.findall(
                        r"取出|拿出|抽出|掏出|塞进|塞入|放进|放入|装进|装入", name
                    )
                )
            ):
                violation.append("单张图片不能确认取放方向，只写当前持有或摆放状态")
            if (
                confirmed_identity == "凛祢"
                and people_count > 1
                and re.search(r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友", name)
            ):
                violation.append("多人画面只写凛祢本人服装，不写动作位置、关系或病情")
            if confirmed_identity == "凛祢" and "凛祢" not in name:
                violation.append("已经确认是凛祢，名字需用凛祢而不是粉色短发少女")
            if confirmed_identity == "其他人物" and "凛祢" in name:
                violation.append("这不是凛祢，不能使用凛祢的名字")
            if not profile and re.search(
                r"凛祢|园神|用户|老婆|亲爱的", name, re.I
            ):
                violation.append("名字包含没有确认身份的人物姓名或聊天称呼")
            if re.search(r"等待|排队|等候|下班|煎|炒|烤|盖饭", name):
                violation.append("名字包含未经确认的活动状态或加工方式")
            if not violation:
                break
            dump(
                f"validation-name-{attempt}.json",
                {"name": name, "violations": violation},
            )
            if attempt == 1:
                if not profile:
                    raise ValueError("UNSUPPORTED_DETAILS")
                instruction = (
                    "只给当前图片里的已确认角色起短名。已确认身份为"
                    + str(confirmed_identity)
                    + "。只写身份与当前可见服装或物品类别，不写动作姿态、位置、其他人物、关系、病情、故事或取放方向。必须保留已确认身份，其他人物不能叫凛祢。只输出name。"
                )
                fallback, _ = await call(
                    sid, "type-identity-fallback", instruction, PROFILE, paths, SCHEMA_B
                )
                name = fallback["name"]
                assert (confirmed_identity != "凛祢" or "凛祢" in name) and (
                    confirmed_identity != "其他人物" or "凛祢" not in name
                )
                assert not re.search(
                    r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友|取出|拿出|塞进|塞入|放进|放入",
                    name,
                )
                break
            prompt += (
                "\n【本次命名规则校正】刚才的名字不符合规则："
                + "；".join(violation)
                + "。请去掉这些没有证据的内容，保留客观主体和确定特征。"
            )
        if profile:
            spatial = list(
                re.finditer(
                    r"(?:(?:站|坐|躺|趴|靠|跪)(?:立|着)?|位)?在[^，。·「」]{1,12}?(?:前|后|旁|边|内|外|上|下)(?:面|侧|方)?",
                    name,
                )
            )
            for n, match in reversed(list(enumerate(spatial))):
                phrase = match.group()
                schema = {
                    "type": "object",
                    "properties": {"unsupported": {"type": "boolean"}},
                    "required": ["unsupported"],
                    "additionalProperties": False,
                }
                prompt = (
                    json.dumps(
                        {
                            "看图观察": a,
                            "完整名称": name,
                            "已确认身份": confirmed_identity,
                            "待核空间短语": phrase,
                        },
                        ensure_ascii=False,
                    )
                    + "\n只对照观察文字判断：待核短语是否增加了观察中没有明确支持、或与观察冲突的场所、空间或人物对应事实？其他人物的状态不算支持当前主体。缺乏支持时unsupported为true；有直接支持时为false。不要用常识或聊天补证据。"
                )
                verdict, _ = await call(
                    sid,
                    "spatial-evidence-" + str(n),
                    "只判断一项空间描述是否有给出的视觉证据，不起名，不补事实。",
                    prompt,
                    [],
                    schema,
                )
                dump(
                    ("spatial-evidence-" + str(n) + ".json"),
                    {"phrase": phrase, "decision": verdict},
                )
                if verdict["unsupported"]:
                    name = name[: match.start()] + name[match.end() :]
            if confirmed_identity == "凛祢" and len(name) < 4:
                name = "凛祢·" + next(
                    (f for f in a["features"] if 2 <= len(f) <= 20), "角色插画"
                )
        assert (
            isinstance(name, str)
            and 4 <= len(name) <= 24
            and not re.search(r"[\\/:*?\"<>|]", name)
        )
    except Exception as e:
        error = type(e).__name__
    row = {
        "id": sid,
        "model": "4B",
        "kind": a.get("kind"),
        "visual": a,
        "profile_provided": profile,
        "name": name,
        "structured_route": special,
        "confirmed_identity": confirmed_identity,
        "seconds": round(time.monotonic() - start, 3),
        "error": error,
    }
    return row
