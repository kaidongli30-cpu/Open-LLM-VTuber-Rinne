"""Localized instructions for repairing Layer 2 v2 content."""

from ..prompt_locale import localized_text


def content_feedback(code, language):
    key, _, detail = code.partition(":")
    messages = {
        "statement_must_start_user": (
            'Start the statement with “The user”.', '記述を「ユーザー」で始める。'
        ),
        "named_resident_update_forbidden": (
            "Remove the pinned row from updated_facts. Add related new material separately, or put a mention of this row in mentioned_facts.",
            "常駐行を updated_facts から外す。関連する新事実は別に追加し、この行への言及は mentioned_facts に入れる。",
        ),
        "statement_first_time": (
            "Use “first time” only with original diary evidence explicitly saying it was a first. Attach that passage or remove the claim.",
            "日記が初めてと明記している場合だけ「初めて」と書く。その原文を添えるか、初めてという記述を削る。",
        ),
        "memory_first_time": (
            "Remove “first time” unless the input explicitly says it.",
            "入力に明記がなければ「初めて」を外す。",
        ),
        "obsolete_words": (
            "Replace relative dates with fixed dates or parts of the month outside verbatim quotations.",
            "逐字引用以外の相対的な日付を、特定の日付や旬に置き換える。",
        ),
        "evidence_not_in_diary": (
            "Copy a supporting excerpt from the diary without changing a character.",
            "裏づけとなる日記原文を一字も変えずに引用する。",
        ),
        "invalid_update_id": (
            "Update only an existing active fact and use each fact ID at most once.",
            "有効な既存事実だけを更新し、同じ番号を二度使わない。",
        ),
        "invalid_retired_id": (
            "Retire only an existing active fact, once. Do not also update that fact.",
            "有効な既存事実だけを一度引退させ、同じ行を更新しない。",
        ),
        "invalid_memory_id": (
            "Update only a memory already present in the memories list.",
            "思い出一覧にある既存の思い出だけを更新する。",
        ),
        "update_and_retire": (
            "A single fact cannot be both updated and retired.", "同じ事実を更新と引退の両方に入れない。"
        ),
        "duplicate_temp_id": (
            "Give every newly added fact its own temp_id.", "新しい事実ごとに異なる temp_id を使う。"
        ),
        "invalid_replacement": (
            "Set replaced_by to the active replacement's fact ID or this batch's new temp_id.",
            "replaced_by に有効な後継の事実番号か今回の新規 temp_id を入れる。",
        ),
        "invalid_duplicate_target": (
            "Set replaced_by to the surviving fact's ID.", "replaced_by に残す事実の番号を入れる。"
        ),
        "invalid_stale_retirement": (
            "Use stale only for temporary facts in the review queue. Keep enduring facts.",
            "stale は再確認対象の短期の事実に限る。長期に有効な事実は残す。",
        ),
        "relationship_practice_done": (
            "A recurring relationship practice stays active after one fulfillment. Use mentioned_facts for repeat performance and changed_today for explicit cancellation.",
            "継続する接し方は一度実行しても有効。再実行は mentioned_facts、明示の取り消しは changed_today。",
        ),
        "promise_stale": (
            "Keep the block 5 item without direct evidence of fulfillment or cancellation. Use plan_done with fulfillment evidence, or changed_today for cancellation.",
            "第5欄は履行や取り消しの直接の根拠がなければ残す。履行は原文を添えて plan_done、取り消しは changed_today。",
        ),
        "promise_done_no_evidence": (
            "Attach original diary proof of fulfillment to plan_done. If only part was done, update the promise to retain the rest.",
            "plan_done には履行の日記原文を添える。一部だけなら未履行分を残すように更新する。",
        ),
        "invalid_review_id": (
            "Use reviewed_facts only for queued facts that were not updated or retired.",
            "reviewed_facts は対象一覧にあり、更新も引退もしていない行に限る。",
        ),
        "invalid_date": ("Use a real date in YYYY-MM-DD.", "実在する日付を YYYY-MM-DD で書く。"),
        "invalid_review_date": ("Use a real review date in YYYY-MM-DD.", "実在する再確認日を YYYY-MM-DD で書く。"),
        "invalid_memory_date": (
            "Use a date_start no earlier than 2025-01-01 and no later than date_end. date_end must be on or before Today.",
            "date_start は2025-01-01以降で date_end 以前とする。date_end は今日以前にする。",
        ),
        "possible_duplicate_memory": (
            "There may already be a memory of this event. Keep one and use the follow-up rules in section 5.",
            "同じ出来事がすでにある可能性がある。重複は増やさず、第五節の続きの規則に従う。",
        ),
        "person_word": (
            "Outside quotations, use the names or roles of the correct people and avoid first and second person.",
            "引用外では人を正しい名前や立場で示し、一人称・二人称を避ける。",
        ),
        "user_word": (
            "Use the localized name for the user, without changing any quoted words.",
            "引用の原文を変えず、本文では「ユーザー」と書く。",
        ),
        "anniversaries_person_reference": (
            "Use the localized names in the special dates line.", "記念日行に日本語の呼び方を使う。"
        ),
        "block_length_target": (
            "Still over the target. Keep locked lines and every source and shorten the oldest permitted lines first.",
            "まだ上限を超えている。固定行と全出典を保ち、指定された最古の範囲から短縮する。",
        ),
        "unchanged_line_modified": (
            "Keep locked lines verbatim with their sources and attribution intact.",
            "固定行は文字、出典、帰属を変えず保つ。",
        ),
        "person_he_in_changed_line": (
            "Replace ambiguous personal pronouns in the new line with the proper person or role.",
            "新しい行で曖昧な代名詞を、対応する人の名前や立場に直す。",
        ),
        "he_word_requires_subject_review": (
            "Check who spoke. Use the user only for that person and identify other speakers correctly.",
            "誰の発言か確認し、ユーザー本人だけを「ユーザー」とする。他の人は適切に示す。",
        ),
        "faded_line_limit_or_date": (
            "Keep a faded line within 180 characters and dates within the month or part of a month. Keep the topic and outcome.",
            "薄めた行は60文字以内、日付は月か旬まで。テーマと結果を保つ。",
        ),
        "review_coverage_mismatch": (
            "Review every requested line exactly once.", "指定された各行を一度ずつ照合する。"
        ),
        "fact_repeated_across_lines": (
            "Use each fact in only one line.", "各事実は一行にだけ使う。"
        ),
        "background_line_overlength": (
            f"Use one summary of at most {detail} characters, keeping conditions and exceptions.",
            f"条件と例外を残し、{detail}文字以内の一文にする。",
        ),
        "promise_agreement_date": (
            f"Include the source-supported agreement date: {detail}",
            f"出典に合う合意日を入れる：{detail}",
        ),
        "memory_multiple_sentences": (
            "Use one sentence on one line.", "一行一文に直す。"
        ),
        "memory_direct_quote": (
            "Describe who did what to whom without quoting speech.", "誰が誰に何をしたかを発言の引用なしで書く。"
        ),
        "precise_body_date": (
            "Use a month or part of a month in the body. Listed special dates may keep exact days.",
            "本文の日付は月か旬までにし、指定された記念日は月日を保ってよい。",
        ),
        "precise_clock": ("Remove detailed clock times.", "詳しい時刻を削る。"),
        "nontransient_unmentioned": (
            "Remove the note about no further mentions unless the source is transient. Keep the fact itself.",
            "出典が transient でない場合は「言及なし」の注記を外し、事実は保つ。",
        ),
        "merge_group_not_reduced": (
            "Use fewer lines for the group, cite each designated fact and retain every rule.",
            "組を前より少ない行にまとめ、指定番号をすべて出典にし、全ルールを保つ。",
        ),
        "merge_group_missing_sources": (
            "Restore the missing rules and cite their fact IDs. Do not substitute omitted entries.",
            "欠けたルールとその事実番号を補い、omitted に移さない。",
        ),
        "memory_id_missing_or_duplicate": (
            "Return this requested memory ID exactly once.", "この思い出の番号を一度だけ返す。"
        ),
        "unexpected_memory_id": (
            "Return only requested IDs, once each.", "指定された番号のみ、一度ずつ返す。"
        ),
        "fact_coverage_mismatch": (
            "Cite exactly the supplied facts in source_fact_ids. Remove unrelated IDs and include every assigned fact.",
            "source_fact_ids にはこの欄の事実だけを使い、無関係な番号を除いて全指定事実を参照する。",
        ),
        "id_in_text": (
            "Keep identifiers in source_fact_ids only.", "識別番号は source_fact_ids にだけ書く。"
        ),
        "duplicate_lines": ("Merge identical lines.", "同一の行を一行にまとめる。"),
    }
    pair = messages.get(key)
    if pair is None:
        return localized_text(
            language, "", "Correct this item using the task's rules.", "タスクの規則に沿ってこの項目を直す。",
        )
    return localized_text(language, "", *pair)
