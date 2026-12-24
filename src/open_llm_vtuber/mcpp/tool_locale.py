"""Localized metadata for tools shipped with Rinne and fixed MCP messages."""

from os.path import abspath
from pathlib import Path

from ..prompt_locale import localized_text
from ..reply_language import ReplyLanguage, current_reply_language
from .types import MCPServer


def mcp_text(zh: str, en: str, ja: str, *, language: object = None) -> str:
    if language is None:
        language = current_reply_language()
    return localized_text(language, zh, en, ja)


_BUNDLED_SCRIPTS = {
    "rinne-library": "mcp_tools/rinne-library-mcp/server.py",
}


def is_bundled_server(server: MCPServer | None) -> bool:
    if server is None:
        return False
    script = _BUNDLED_SCRIPTS.get(server.name)
    if script is None or not server.args:
        return False
    root = Path(__file__).absolute().parents[3]
    cwd = Path(server.cwd) if server.cwd else Path.cwd()
    return Path(abspath(cwd / server.args[0])) == root / script


_DESCRIPTIONS = {
    ("rinne-library", "library_list_files"): (
        "List files in Rinne’s local library. Filter by filename, folder, or file type. File contents are outside the search scope. kind accepts all, document, image, or video. Use paths relative to documents/, images/, or videos/ for folder.",
        "凜祢のローカル資料庫のファイルを一覧表示します。ファイル名・フォルダ・種類で絞り込み、本文は検索しません。kind は all、document、image、video から選びます。folder には documents/、images/、videos/ 以下の相対パスを指定してください。",
    ),
    ("rinne-library", "library_list_folders"): (
        "Browse actual folders in Rinne’s library without reading file contents. folder is relative to the library. With kind=all and no documents/, images/, or videos/ prefix, browse all three roots. Direct subfolders are listed by default. Use recursive=true for the whole tree. The result also contains names and paths for all descendant files under the selected folder. Pass files directly to the appropriate read tool without listing each level again. No file contents have been opened.",
        "凜祢の資料庫に実在するフォルダを閲覧します。ファイル本文は読みません。folder は資料庫からの相対パスです。documents/、images/、videos/ の接頭辞がなく kind=all の場合は、三種類すべてのルートを参照します。既定では直下のフォルダを一覧にし、全階層を展開する場合は recursive=true を指定します。一覧には選んだフォルダ以下の全ファイル名とパスも含まれます。中身を見るときは階層をたどり直さず、files を読み取りツールに直接渡せます。本文は開いていません。",
    ),
    ("rinne-library", "library_find_by_filename"): (
        "Search filenames recursively under documents/, images/, and videos/. Separate keywords with spaces. Full keyword matches rank ahead of partial matches. There is no depth limit. kind=all includes every file format. Return complete keyword matches directly. If there are none, a local BGE model can supplement the results with semantically similar filenames. Folder names are excluded. query is a compatibility alias for models that use it after seeing earlier results. The search covers filenames only and does not read documents, images, or videos.",
        "documents/、images/、videos/ 以下のファイル名を再帰的に検索します。複数のキーワードは空白で区切ります。全語に一致する結果を先に、部分一致を後に返します。階層の深さに制限はなく、kind=all では全形式が対象です。全語に一致する結果があればそのまま返し、なければローカル BGE で意味の近いファイル名を補えます。フォルダ名は照合しません。query は前のツール結果を見たモデルが使う場合の互換エイリアスです。対象はファイル名だけで、文書、画像、動画の中身は読みません。",
    ),
    ("rinne-library", "library_read_document"): (
        "Read a portion of the contents of a txt, md, pdf, or docx document. Increase start to continue reading. file_id, path, and file_path are compatibility aliases for file_id_or_path.",
        "txt、md、pdf、docx 文書の本文を一部読み取ります。続きを読むには start を増やしてください。file_id、path、file_path は file_id_or_path の互換エイリアスです。",
    ),
    ("rinne-library", "library_view_image"): (
        "View the original library image. Pass a file ID, relative path, or compatibility alias.",
        "資料庫の元画像を表示します。ファイル ID、相対パス、または互換エイリアスを指定してください。",
    ),
    ("rinne-library", "library_read_video_analysis"): (
        "Read a previous observation of this same video. Do not infer its contents from the filename. This observation was not made to answer the current question, so retain its original scope and uncertainty. Cached observations cannot be read after the video changes.",
        "同じ動画について以前に完了した観察を読み取ります。ファイル名から動画の中身を推測しないでください。今回の質問に合わせた再分析ではないため、元の観察範囲と不確かさを保ってください。動画が変わった場合は以前の観察を読み取れません。",
    ),
}

_PARAMETERS = {
    "filename": ("Filename including the extension", "拡張子を含むファイル名"),
    "kind": ("File type", "ファイルの種類"),
    "folder": ("Relative folder path", "フォルダの相対パス"),
    "name_contains": ("Substring of the filename", "ファイル名に含まれる文字列"),
    "recursive": ("Include nested folders", "下位フォルダも含める"),
    "name": ("Filename keywords", "ファイル名のキーワード"),
    "query": ("Compatibility alias for name", "name の互換エイリアス"),
    "limit": ("Maximum number of matches", "一致結果の上限"),
    "semantic": ("Enable semantic filename lookup", "ファイル名の意味検索を有効にする"),
    "min_score": ("Minimum semantic match score", "意味検索の最低スコア"),
    "file_id_or_path": ("File ID or relative path", "ファイル ID または相対パス"),
    "file_id": ("Compatibility alias for file_id_or_path", "file_id_or_path の互換エイリアス"),
    "path": ("Compatibility alias for file_id_or_path", "file_id_or_path の互換エイリアス"),
    "file_path": ("Compatibility alias for file_id_or_path", "file_id_or_path の互換エイリアス"),
    "start": ("Starting character offset", "読み取り開始位置の文字オフセット"),
    "max_chars": ("Maximum characters to read", "読み取る文字数の上限"),
}


def localize_tool_metadata(
    server_name: str, tool_name: str, description: str | None,
    properties: dict, language: ReplyLanguage,
) -> tuple[str | None, dict]:
    translation = _DESCRIPTIONS.get((server_name, tool_name))
    if language == "zh" or translation is None:
        return description, properties
    index = 0 if language == "en" else 1
    return translation[index], {
        name: {**schema, "description": _PARAMETERS[name][index]}
        if name in _PARAMETERS else schema
        for name, schema in properties.items()
    }
