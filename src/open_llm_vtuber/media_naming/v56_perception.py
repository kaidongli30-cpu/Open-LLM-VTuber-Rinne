"""v56 port: only reachable code; prompts/rules retained from MON-139 evidence."""

import json
import re
import time

from functools import partial

from ..prompt_locale import localized_text
from .locale import (
    character_name,
    is_character_named,
    localized_transcript,
    target_intro,
)
from .v56_focus import focus, old_reply_heading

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


def no_history_focus(x, language="zh"):
    return {
        "target_message": "",
        "target_position": None,
        "attachments_in_message": 0,
        "before_user": [],
        "after_user": [],
        "unverified_old_reply": [],
        "prior_background_reply": [],
        "history_unavailable": True,
    }, target_intro(x["kind"], language)


async def perceive(x, history, prepared, artifacts, call, *, language="zh"):
    t = partial(localized_text, language)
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
            aprompt = t(
                "这是同一视频从左到右、从上到下的顺序抽帧。请概括主要场景及末段到达处，不把最后一个局部当作整段唯一内容。区分镜头移动与对象运动，缺少证据时不补动作。",
                "These are chronological frames from one video, ordered left to right and top to bottom. Summarize its main scenes and where it arrives near the end. Do not treat the final close-up as the whole video. Distinguish camera movement from subject movement and do not add actions without evidence.",
                "同じ動画の時系列のコマで、左から右、上から下に並んでいます。主な場面と終盤の到着先をまとめ、最後の一部分だけを動画全体と見なしません。カメラの動きと被写体の動きを区別し、証拠のない動作は補いません。",
            )
        else:
            classpaths = paths
            aprompt = t(
                "判断这张图片的可见内容。",
                "Identify what is visible in this image.",
                "この画像に実際に見える内容を判断してください。",
            )
        classify = t(
            CLASSIFY,
            "Judge only the attached image or consecutive frames from the same video. Do not guess names, places, or stories. Output JSON. Set kind to one exact schema value: 角色插画 (character illustration), 真人照片 (photo of a real person), 风景建筑 (landscape or architecture), 食物 (food), or 其他 (other). Describe the visible subject in English. List up to three clearly visible appearance or setting details in features, in English. For video look at the final frames and state the main place reached at the end.",
            "実際に添付された画像、または同じ動画の連続するコマだけを見て、人物名、場所、物語は推測しません。JSONを出力します。kindは固定値の「角色插画」（キャラクターイラスト）、「真人照片」（実写人物）、「风景建筑」（風景・建築）、「食物」（食べ物）、「其他」（その他）から選びます。subjectは見える主体を日本語で明確に書き、featuresには明確に見える外見や場所を日本語で三つまで挙げます。動画では最後のコマを見て最終的に到着した主な場所を示します。",
        )
        a, _ = await call(sid, "visual", classify, aprompt, classpaths, SCHEMA_A)
        assert a["kind"] in SCHEMA_A["properties"]["kind"]["enum"]
        assert isinstance(a["subject"], str) and isinstance(a["features"], list)
        profile = x["kind"] == "image" and a["kind"] == "角色插画"
        meta, prompt = (
            focus(x, history, language)
            if history is not None
            else no_history_focus(x, language)
        )
        dump("focus.json", meta)
        special = None
        namesystem = t(
            SYSTEM,
            """Give this one file an accurate short English name of 6 to 20 characters, including the subject and one confirmed feature. Prioritize accuracy and do not invent a story. Do not include a date, extension, photographer, mood, getting off work, or other guessed background.
Use the image first. The user's explanation for this file and earlier background may establish a place or purpose. The old assistant may be describing the wrong image and cannot override what is visible. Other attachments to the message are not the target.
Take place names only from the supplied background. Do not guess a city or castle from architecture. Omit unreadable signage. For food, use only confirmed ingredients and avoid preparation guesses such as frying, stir-frying, roasting, or a rice bowl. Standing does not show waiting or queuing. Describe only visible actions such as holding hands or spreading arms, without writing a preparatory action as completed.
Name what appears in the current image. Do not say what the people in the chat are doing together or give unconfirmed people names. For videos examine the start, middle, and end, including the main place reached at the end. Ignore meaningless transcripts. Include at least one subject and feature, rather than only image, photo, video, or a person's name.
Do not infer the filming time or season from send time, indoor lighting, or other experiences. You may retain visible natural phenomena and content labels the user explicitly gave for this file. Output only JSON: {"name":"short English name"}.""",
            """現在の一つのファイルに6〜20文字の正確な日本語の短い名前を付けます。主体と確認できる特徴を一つ入れ、正確さを優先し、物語を作りません。日付、拡張子、撮影者、気分、仕事帰りなど推測した背景は名前に入れません。
画像を優先し、このファイルについてのユーザー説明や前の背景から場所や用途を補えます。以前のアシスタントの具体的な描写は画像違いの場合があり、実際の画面を優先します。同じメッセージのほかの添付は今回の対象ではありません。
地名は与えられた背景原文だけから取り、建物の外観で都市や城を推測しません。看板が読めないときは書きません。食べ物は確認できる食材だけを書き、揚げる、炒める、焼く、丼物などの調理法や形式は推測しません。立っているだけで待機や行列とは判断せず、手をつなぐ、両腕を広げるなど見える動作だけを書き、準備中の行動を完了としません。
現在の画像を描写し、会話の二人が一緒に何をしているかは書かず、未確認の人物に名前を付けません。動画は冒頭、中盤、最後を確認し、終盤の主な場所を見落とさないでください。意味のない文字起こしは使いません。少なくとも一つの主体と特徴を入れ、「画像」「写真」「動画」や人名だけで終えません。
送信時間、室内照明、別の経験から撮影時刻や季節を推測しません。画像に現れる自然現象や、ユーザーがこのファイルに明示した内容のラベルは残せます。JSONだけを返します：{"name":"日本語の短い名前"}。""",
        )
        profile_prompt = t(
            PROFILE,
            "【Known character background, for identity matching only】Sonogami Rinne is the user's AI companion. She typically has short pink hair, brown eyes, and a side braid. Her outfit varies. If the user shows her own character art, outfit, or CG and the appearance matches, use Rinne instead of a generic label such as girl with short pink hair. Do not call a character with a different hair color or appearance Rinne. This background is not evidence of a particular action, place, or story.",
            "【既知のキャラクター情報。身元の照合専用】園神凜祢はユーザーのAIパートナーです。ピンクの短髪、茶色の瞳、横の編み込みがよく見られ、服装は変わります。ユーザーが本人の立ち絵、服装、CGを示し、外見も一致するなら、ピンクの短髪の少女などの一般名ではなく「凜祢」と書きます。髪色が違う人物や別人を凜祢と決めつけません。この情報は特定の動作、場所、物語を裏付けません。",
        )
        people_count = 0
        confirmed_identity = None
        if profile:
            prompt = prompt.split(old_reply_heading(language), 1)[0]
            prompt += t(
                "\n【本文件实际初步观察，仍须以图像核对】",
                "\n【Preliminary observations of this file. Verify against the image】",
                "\n【このファイルの予備観察。画像で要確認】",
            ) + json.dumps(a, ensure_ascii=False)
            namesystem += t(
                "\n物品须区分图案载体与画中人物，无法确认物品细类时用宽称。单张照片只写当前静态，不推测取放方向。不能将另一人物的动作、状态或关系安到已确认人物身上。",
                "\nDistinguish an object bearing an image from the person depicted. Use a broader term if the precise object type is unclear. A single photo shows only a static state. Do not infer whether something was put in or taken out. Do not attribute another person's action, state, or relationship to the confirmed character.",
                "\n絵柄が付いた物品と描かれた人物を区別し、物品の細かな種類が不明なら広い呼び方にします。一枚の写真は現在の静止状態だけを示し、出し入れの方向を推測しません。別の人物の動作、状態、関係を確認済みの人物のものにしません。",
            )
            charsystem = (
                t(
                    "只判断当前角色是否符合已知人物身份。",
                    "Judge only whether this character matches the known identity. ",
                    "現在のキャラクターが既知の人物と一致するかだけを判断してください。",
                )
                + profile_prompt
                + t(
                    " 只输出JSON：identity取凛祢或其他人物；不要写人物介绍或描述。",
                    " Return JSON only. For identity, use the exact schema value 凛祢 (Rinne) or 其他人物 (another person). Do not include a biography or description.",
                    " JSONだけを返します。identityはスキーマの固定値「凛祢」（凜祢）または「其他人物」（別人）を使い、人物紹介や描写は書きません。",
                )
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
                namesystem += t(
                    "\n【本图身份已单独核对】当前人物为凛祢，名字必须包含“凛祢”，再加一项当前可见的动作或衣服特征；不必重复头发、眼睛等外貌资料。",
                    "\n【Identity independently checked】The current character is Rinne. The name must include Rinne and one visible action or clothing feature. Do not repeat hair or eye details.",
                    "\n【画像の人物の身元は確認済み】今の人物は凜祢です。名前には「凜祢」と、現在見える動作または服装の特徴を一つ入れてください。髪や目の情報を繰り返す必要はありません。",
                )
            else:
                namesystem += t(
                    "\n【本图身份已单独核对】当前是其他人物，禁止叫凛祢，只写实际可见的人物外观或画面。",
                    "\n【Identity independently checked】This is another person. Do not name them Rinne. Describe only the visible appearance or scene.",
                    "\n【画像の人物の身元は確認済み】今の人物は別人です。凜祢と呼ばず、実際に見える外見か場面だけを書きます。",
                )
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
            detail_system = t(
                "只识别已确认角色本人的一件主要衣物；若角色印在实物上，识别该物品载体，不写持有者衣服。noun必须填物品名词，不能只填颜色；color单独填可确认颜色，不清楚则空。不写人名、外貌、配饰、动作、位置、病情、关系、故事或列举。只返回noun和color。",
                "Identify one main garment worn by the confirmed character. If the character is printed on a physical object, identify the object bearing the image, not the holder's clothes. noun must contain an object noun and cannot be a color alone. Put a confirmed color in color, or leave it empty if unclear. Do not give personal names, appearance, accessories, actions, positions, health conditions, relationships, stories, or lists. Return only noun and color.",
                "確認済みの人物本人の主な服を一つだけ識別します。実物にキャラクターが印刷されている場合、持っている人の服ではなく絵柄の付いた物品を識別します。nounには物品名を入れ、色だけにしません。確認できる色はcolorに分け、不明なら空欄にします。人名、外見、小物、動作、位置、病状、関係、物語、列挙は書きません。nounとcolorだけ返します。",
            )
            for detail_attempt in range(2):
                detail, _ = await call(
                    sid,
                    "character-object-" + str(detail_attempt),
                    detail_system,
                    t(
                        "目标身份已确认：凛祢，粉色短发、侧边编发。只以附图核对她本人的主要衣物或印有她的物品载体。",
                        "The confirmed character is Rinne, with short pink hair and a side braid. Use only the attached image to check her main garment or the object bearing her image.",
                        "確認済みの人物は凜祢です。ピンクの短髪で、横に編み込みがあります。添付画像だけで、本人の主な服または凜祢が印刷された物品を確認してください。",
                    ),
                    paths,
                    ds,
                )
                noun, color = detail["noun"], detail["color"]
                if language == "en":
                    noun, color = " ".join(noun.split()), " ".join(color.split())
                else:
                    noun, color = re.sub(r"\s+", "", noun), re.sub(r"\s+", "", color)
                unsupported = (
                    bool(
                        re.search(
                            r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友|持|拿|取|塞|凛祢|[，,、；;。]",
                            noun,
                        )
                    )
                    or not noun
                    or noun == color
                    or (language != "zh" and is_character_named(noun, language))
                )
                if not unsupported:
                    break
                detail_system += t(
                    " 上一次没有给出允许的物品名词，这次只填一件衣物或物品载体及其颜色。",
                    " The previous response did not give an allowed object noun. Supply just one garment or object bearing the image and its color.",
                    " 前回は条件を満たす物品名がありませんでした。服または絵柄の付いた物品を一つと、その色だけを入れてください。",
                )
            assert not unsupported
            color_in_noun = (
                color.casefold() in noun.casefold()
                if language == "en"
                else color in noun
            )
            color = color if not color_in_noun else ""
            name = (" " if language == "en" else "").join(
                part for part in (character_name(language), color, noun) if part
            )
            special = "character-visible-object"
        elif a["kind"] == "食物" and meta["target_message"].strip():
            special = "food"
            foodsystem = t(
                '只从用户原文抽取肯定指称当前餐食实际包含的食材名；排除否定、猜测、想做但未做、其他餐食的食材。每项必须是原文中连续出现的名词片段，不添字，不推测烹饪方式、菜名或谁做的。没有明确食材则返回空列表。输出JSON：{"ingredients":["原文中的食材"]}。',
                'Extract only ingredient names that the user explicitly says are present in this meal. Exclude negation, guesses, plans that did not happen, and ingredients of other meals. Each item must be a contiguous noun fragment from the source, without additions or guesses about cooking technique, dish name, or cook. If none is explicit, return an empty list. Output JSON: {"ingredients":["ingredient in the original text"]}.',
                'ユーザーの原文でこの食事に実際に入っていると肯定される食材名だけを抜き出します。否定、推測、作りたかったが作っていないもの、別の食事の食材は除きます。各項目は原文の連続した名詞句とし、文字を足さず、調理法、料理名、作った人は推測しません。明確な食材がなければ空の配列を返します。JSON形式：{"ingredients":["原文中の食材"]}。',
            )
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
                    t(
                        "只摘取用户原文明说已经做好的、属于当前餐食的完整菜名。必须逐字复制一个连续片段，不改写、不添字。排除其他餐次、未做的计划与猜测；没有则空。只输出dish。",
                        "Copy only the full name of a dish the user's original text explicitly says is already prepared and belongs to this meal. Copy one contiguous excerpt verbatim, without changes or additions. Exclude other meals, plans that did not happen, and guesses. Leave blank if absent. Output only dish.",
                        "ユーザーの原文で完成済みと明言され、この食事に属する料理の正式な名前だけを抜き出します。連続する一箇所を一字ずつ写し、書き換えたり足したりしません。別の食事、未実施の計画、推測は除外し、なければ空欄にします。dishだけ出力します。",
                    ),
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
                name = t("与", " and ", "と").join(dict.fromkeys(ingredients))
                if len(name) < 4:
                    name = t("餐食·", "Meal·", "食事·") + name
            else:
                special = None
        if not profile:
            prompt += t(
                "\n【身份约束】当前没有确认人物身份。禁止在名字中加入凛祢、用户或老婆；只描述画面中的场所和主体，不推测人物的活动、人数、身份或关系。风景建筑优先写场所和物体，省略偶然入镜路人的动作。",
                "\n【Identity constraint】No identity has been confirmed. Do not put Rinne, the user, or terms like wife in the name. Describe only the visible scene and subject, without guessing a person's activity, the number of people, their identity, or a relationship. For landscapes and architecture, prioritize places and objects, omitting the actions of incidental passersby.",
                "\n【身元の制約】人物の身元は確認されていません。名前に凜祢、ユーザー、妻などの呼び名を入れません。見える場所と主体だけを描写し、人物の活動、人数、身元、関係は推測しません。風景や建物では場所と物を優先し、偶然写り込んだ通行人の動作は省きます。",
            )
        if x["kind"] == "video":
            paths = [tile]
            prompt += (
                t(
                    "\n【同一视频的顺序抽帧】所附一张图包含两行四列画面，从左到右、从上到下按时间顺序；右下角为接近结束的画面。抽帧少于8张时重复相邻帧补齐，没有增加别的视频。请命名原视频内容，不要叫拼图。\n【整段顺序画面的初步观察，仍需以实际图片核对】",
                    "\n【Chronological frames from the same video】The attached image contains two rows and four columns, ordered left to right and top to bottom. The lower right is near the end. When fewer than eight frames were extracted, neighboring frames were repeated to fill the grid. No other video was added. Name the original video content, not the grid.\n【Preliminary observations of the full sequence. Verify against the image】",
                    "\n【同じ動画の時系列のコマ】添付画像は二行四列で、左から右、上から下に時系列で並び、右下が終わりに近い場面です。八コマ未満の場合は隣接するコマを繰り返して埋めており、別動画を足してはいません。コマ割り画像ではなく元の動画の内容に名前を付けます。\n【一連のコマの予備観察。画像で要確認】",
                )
                + json.dumps(a, ensure_ascii=False)
                + t(
                    "\n【声音自动转写】",
                    "\n【Automatic audio transcript】",
                    "\n【音声の自動文字起こし】",
                )
                + localized_transcript(prepared.transcript, language)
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
                violation.append(
                    t(
                        "单张图片不能确认取放方向，只写当前持有或摆放状态",
                        "A single image cannot establish the direction of insertion or removal. Describe only what is visibly held or where it rests",
                        "一枚の画像では出し入れの方向を確認できません。現在の所持か置かれた状態だけを書いてください",
                    )
                )
            if (
                confirmed_identity == "凛祢"
                and people_count > 1
                and re.search(r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友", name)
            ):
                violation.append(
                    t(
                        "多人画面只写凛祢本人服装，不写动作位置、关系或病情",
                        "In a group scene describe only Rinne's own clothing, without poses, position, relationships, or health conditions",
                        "複数人の場面では凜祢本人の服装だけを書き、動作、位置、関係、病状を入れません",
                    )
                )
            if confirmed_identity == "凛祢" and not is_character_named(name, language):
                violation.append(
                    t(
                        "已经确认是凛祢，名字需用凛祢而不是粉色短发少女",
                        "The character is confirmed as Rinne. Use Rinne rather than a generic description such as girl with short pink hair",
                        "凜祢と確認済みなので、ピンクの短髪の少女といった一般的な表現ではなく凜祢と書きます",
                    )
                )
            if confirmed_identity == "其他人物" and is_character_named(name, language):
                violation.append(
                    t(
                        "这不是凛祢，不能使用凛祢的名字",
                        "This character is not Rinne. Do not use her name",
                        "この人物は凜祢ではないので、凜祢の名前を使いません",
                    )
                )
            if not profile and (
                is_character_named(name, language)
                or re.search(
                    r"凛祢|园神|用户|老婆|亲爱的", name, re.I
                )
            ):
                violation.append(
                    t(
                        "名字包含没有确认身份的人物姓名或聊天称呼",
                        "The name contains an unconfirmed personal name or a form of address from the chat",
                        "確認できていない人物名または会話での呼び名が入っています",
                    )
                )
            if (
                re.search(r"等待|排队|等候|下班|煎|炒|烤|盖饭", name)
                or (
                    language == "en"
                    and re.search(
                        r"\b(?:waiting|queuing|queueing|off work|stir-fried|pan-fried|roasted|rice bowl)\b",
                        name,
                        re.I,
                    )
                )
                or (
                    language == "ja"
                    and re.search(r"待機|順番待ち|行列|仕事帰り|炒め|揚げ|丼", name)
                )
            ):
                violation.append(
                    t(
                        "名字包含未经确认的活动状态或加工方式",
                        "The name contains an unconfirmed activity, state, or preparation method",
                        "確認できていない活動、状態、調理法が名前に入っています",
                    )
                )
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
                    t(
                        "只给当前图片里的已确认角色起短名。已确认身份为",
                        "Give a short name only for the verified character in this image. The confirmed identity value is ",
                        "現在の画像にいる確認済みの人物だけに短い名前を付けます。確認済みの身元の値は",
                    )
                    + str(confirmed_identity)
                    + t(
                        "。只写身份与当前可见服装或物品类别，不写动作姿态、位置、其他人物、关系、病情、故事或取放方向。必须保留已确认身份，其他人物不能叫凛祢。只输出name。",
                        ". Include only identity and the visible garment or object category. Do not include an action, pose, location, other people, relationships, health, a story, or the direction of insertion or removal. Preserve the confirmed identity. Write Rinne only when that identity is confirmed. Output only name.",
                        "です。身元と現在見える服または物品の種類だけを書き、動作、姿勢、場所、別人、関係、病状、物語、出し入れの方向は書きません。確認済みの身元を保ち、別人を凜祢と呼びません。nameだけ出力します。",
                    )
                )
                fallback, _ = await call(
                    sid,
                    "type-identity-fallback",
                    instruction,
                    profile_prompt,
                    paths,
                    SCHEMA_B,
                )
                name = fallback["name"]
                assert (
                    confirmed_identity != "凛祢" or is_character_named(name, language)
                ) and (
                    confirmed_identity != "其他人物"
                    or not is_character_named(name, language)
                )
                assert not re.search(
                    r"站|坐|躺|趴|跪|靠|牵|抱|病|同学|朋友|取出|拿出|塞进|塞入|放进|放入",
                    name,
                )
                break
            prompt += (
                t(
                    "\n【本次命名规则校正】刚才的名字不符合规则：",
                    "\n【Naming correction】The previous name did not follow these rules: ",
                    "\n【命名の修正】前の名前は次の規則に沿っていません：",
                )
                + t("；", "; ", "、").join(violation)
                + t(
                    "。请去掉这些没有证据的内容，保留客观主体和确定特征。",
                    ". Remove those unsupported details and keep the objective subject and confirmed feature.",
                    "。裏付けのない内容を取り除き、客観的な主体と確認済みの特徴を残してください。",
                )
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
                prompt = json.dumps(
                    {
                        t("看图观察", "visual_observation", "画像の観察"): a,
                        t("完整名称", "full_name", "名前の全文"): name,
                        t(
                            "已确认身份", "confirmed_identity", "確認済みの身元"
                        ): confirmed_identity,
                        t(
                            "待核空间短语",
                            "spatial_phrase_to_check",
                            "確認する位置の表現",
                        ): phrase,
                    },
                    ensure_ascii=False,
                ) + t(
                    "\n只对照观察文字判断：待核短语是否增加了观察中没有明确支持、或与观察冲突的场所、空间或人物对应事实？其他人物的状态不算支持当前主体。缺乏支持时unsupported为true；有直接支持时为false。不要用常识或聊天补证据。",
                    "\nUse only the observation. Does this phrase add an unsupported or contradictory claim about a place, a spatial relation, or which person a fact concerns? Another person's state is not evidence about the current subject. Set unsupported to true if there is no support, or false when it is directly supported. Do not use general knowledge or chat to fill gaps.",
                    "\n観察の文章だけを根拠に、確認する表現が観察に裏付けられていないか矛盾する場所、位置関係、人物との対応関係を足していないか判断します。別の人物の状態は対象者の証拠になりません。裏付けがなければunsupportedをtrue、直接の裏付けがあればfalseにします。一般知識や会話で証拠を補いません。",
                )
                verdict, _ = await call(
                    sid,
                    "spatial-evidence-" + str(n),
                    t(
                        "只判断一项空间描述是否有给出的视觉证据，不起名，不补事实。",
                        "Judge only whether the supplied visual evidence supports one spatial description. Do not name the file or add facts.",
                        "一つの位置の描写に、与えられた視覚的根拠があるかだけを判断します。命名したり事実を足したりしません。",
                    ),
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
                name = (
                    character_name(language)
                    + "·"
                    + next(
                        (f for f in a["features"] if 2 <= len(f) <= 20),
                        t("角色插画", "Illustration", "イラスト"),
                    )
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
