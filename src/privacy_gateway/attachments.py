import base64
import binascii
import io
import platform
import re
import subprocess
import sys
import threading
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree

from .errors import GatewayError, require

MAX_BYTES = 2 * 1024 * 1024
MAX_TEXT = 40_000
MAX_PARTS = 4
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FORMATS = {
    "application/pdf": "pdf",
    DOCX: "docx",
    "image/jpeg": "jpeg",
    "image/png": "png",
    "application/json": "text",
    "application/xml": "text",
    "application/yaml": "text",
    "application/javascript": "text",
    "application/x-ndjson": "text",
}
TEXT_SUFFIXES = {
    "txt",
    "md",
    "csv",
    "tsv",
    "json",
    "jsonl",
    "yaml",
    "yml",
    "toml",
    "xml",
    "log",
    "py",
    "js",
    "ts",
    "jsx",
    "tsx",
    "html",
    "css",
    "sql",
    "go",
    "rs",
    "java",
    "sh",
    "swift",
    "c",
    "h",
    "cpp",
    "diff",
    "patch",
    "ini",
}
SUFFIXES = {"pdf": "pdf", "docx": "docx", "png": "png", "jpg": "jpeg", "jpeg": "jpeg"}
NATIVE_SLOT = threading.BoundedSemaphore(1)

ATTACHMENT_MESSAGES = {
    "attachment_limit": "Файл превышает допустимый размер или объём извлечённого текста.",
    "too_many_attachments": "Шлюз поддерживает до четырёх вложений в запросе вместе с историей.",
    "attachment_no_text": "В изображении или на одной из страниц PDF не удалось прочесть текст. Вставьте текст или приложите документ с текстовым слоем.",
    "attachment_not_text": "Для текстового файла требуется читаемый текст в UTF-8.",
    "attachment_reader_busy": "Шлюз уже читает другой документ. Повторите загрузку через несколько секунд.",
    "attachment_reader_unavailable": "Локальный модуль чтения документов сейчас недоступен.",
    "attachment_type_mismatch": "Тип файла расходится с его содержимым или расширением.",
    "attachment_type_unsupported": "Выберите текстовый файл, DOCX, PDF с текстовым слоем, PNG или JPEG.",
    "attachment_citations_unsupported": "Цитаты с координатами требуют исходного документа. Для текстовой обработки отключите ссылки на позиции в файле.",
    "invalid_attachment": "Локальный модуль не смог прочитать это вложение.",
    "embedded_binary_unsupported": "В тексте найдены закодированные двоичные данные. Приложите исходный файл отдельно.",
    "remote_attachment": "Приложите файл с устройства. Внешний URL нельзя проверить локально.",
    "unsupported_attachment_source": "Шлюз принимает содержимое вложения или ID ранее загруженного локального файла.",
    "local_file_not_found": "Файл недоступен в этом подключении или истёк срок хранения. Приложите его снова.",
    "upload_capacity": "Локальное хранилище вложений заполнено. Удалите использованные файлы.",
}


def format_for(media, filename):
    require(isinstance(media, str) and len(media) <= 128, "attachment_type_unsupported", 422)
    require(isinstance(filename, str) and len(filename) <= 512, "invalid_attachment", 422)
    suffix = Path(filename).suffix.lower().lstrip(".")
    extension = "text" if suffix in TEXT_SUFFIXES else SUFFIXES.get(suffix)
    mime = media.lower()
    if mime in {"", "application/octet-stream"}:
        kind = extension
    else:
        kind = "text" if re.fullmatch(r"text/[a-z0-9.+-]+", mime) else FORMATS.get(mime)
        require(not extension or extension == kind, "attachment_type_mismatch", 422)
    require(bool(kind), "attachment_type_unsupported", 422)
    return kind


def checked_text(value):
    require(isinstance(value, str) and value.strip(), "attachment_no_text", 422)
    require(len(value) <= MAX_TEXT, "attachment_limit", 413)
    require(
        not re.search(r"[\x00-\x08\x0b\x0e-\x1f\x7f\ud800-\udfff]", value),
        "attachment_not_text",
        422,
    )
    require(
        not re.search(r"(?i)data:[^,\s]{0,180};base64,", value)
        and not re.search(r"(?:^|\s)(?:JVBERi0|iVBORw0KGgo|UEsDB[A-Z])[A-Za-z0-9+/=]{32,}", value),
        "embedded_binary_unsupported",
        422,
    )
    return value


def utf8(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeError:
        raise GatewayError("attachment_not_text", 422) from None


def word_text(raw):
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            names = [item.filename for item in entries]
            require(
                len(entries) <= 512
                and len(set(names)) == len(names)
                and "word/document.xml" in names
                and "[Content_Types].xml" in names,
                "invalid_attachment",
                422,
            )
            main = archive.getinfo("word/document.xml")
            require(main.file_size <= MAX_BYTES and not main.flag_bits & 1, "attachment_limit", 413)
            with archive.open(main) as source:
                xml = utf8(source.read(MAX_BYTES + 1))
            require(
                "\x00" not in xml and "<!DOCTYPE" not in xml and "<!ENTITY" not in xml,
                "invalid_attachment",
                422,
            )
            document = ElementTree.fromstring(xml)
    except (
        OSError,
        ValueError,
        RuntimeError,
        EOFError,
        zipfile.BadZipFile,
        zlib.error,
        ElementTree.ParseError,
    ):
        raise GatewayError("invalid_attachment", 422) from None
    require(document.tag == word + "document", "invalid_attachment", 422)
    body = document.find(word + "body")
    require(body is not None, "invalid_attachment", 422)
    pieces = []
    stack = [body]
    omitted = {word + tag for tag in ("del", "moveFrom", "drawing", "pict", "object", "rPr")}
    while stack:
        node = stack.pop()
        if node.tag in omitted:
            continue
        if node.tag == word + "r" and node.find(word + "rPr/" + word + "vanish") is not None:
            continue
        if node.tag == word + "t":
            pieces.append(node.text or "")
        elif node.tag in {word + "p", word + "br"}:
            pieces.append("\n")
        elif node.tag == word + "tab":
            pieces.append("\t")
        stack.extend(reversed(node))
    return "".join(pieces).strip()


def native_text(raw, kind):
    require(platform.system() == "Darwin", "attachment_reader_unavailable", 422)
    contents = Path(sys.prefix).parent.parent
    if contents.name == "Contents" and Path(sys.prefix).parent.name == "Resources":
        helper = contents / "Helpers/ReadAttachment"
        require(helper.is_file(), "attachment_reader_unavailable", 503)
        command = [str(helper)]
    else:
        command = [
            "/usr/bin/swift",
            str(Path(__file__).with_name("native") / "ReadAttachment.swift"),
        ]
    require(NATIVE_SLOT.acquire(blocking=False), "attachment_reader_busy", 429)
    try:
        try:
            result = subprocess.run(
                [
                    "/usr/bin/sandbox-exec",
                    "-p",
                    "(version 1)(allow default)(deny network*)",
                    *command,
                    kind,
                ],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise GatewayError("attachment_reader_unavailable", 503) from None
    finally:
        NATIVE_SLOT.release()
    require(result.returncode != 3, "attachment_no_text", 422)
    require(result.returncode != 4, "attachment_reader_unavailable", 503)
    require(result.returncode == 0, "invalid_attachment", 422)
    return utf8(result.stdout)


def extract(raw, kind):
    require(0 < len(raw) <= MAX_BYTES, "attachment_limit", 413)
    if kind == "text":
        value = utf8(raw)
    elif kind == "docx":
        value = word_text(raw)
    else:
        signature = {"pdf": b"%PDF-", "png": b"\x89PNG\r\n\x1a\n", "jpeg": b"\xff\xd8\xff"}
        require(raw.startswith(signature[kind]), "attachment_type_mismatch", 422)
        value = native_text(raw, kind)
    return checked_text(value)


def encoded_data(value, media="", filename="", image=False):
    require(isinstance(value, str), "invalid_attachment", 422)
    if value.startswith("data:"):
        header, comma, value = value.partition(",")
        parsed = re.fullmatch(r"data:([a-zA-Z0-9.+/-]+);base64", header)
        require(comma and parsed, "invalid_attachment", 422)
        require(not media or media == parsed[1], "attachment_type_mismatch", 422)
        media = parsed[1]
    require(0 < len(value) <= 4 * ((MAX_BYTES + 2) // 3), "attachment_limit", 413)
    kind = format_for(media, filename)
    require(not image or kind in {"png", "jpeg"}, "attachment_type_mismatch", 422)
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise GatewayError("invalid_attachment", 422) from None
    return extract(raw, kind)
