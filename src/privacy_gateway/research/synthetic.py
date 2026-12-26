"""Fictional, programmatically annotated examples; these are not human gold."""

import hashlib
import random
import re

from .sources import TRAIN_LABELS

LABELS = tuple(TRAIN_LABELS)
REVISION = "local-fictional-v2.1"

# Each semantic family, including its translations, is assigned before identities exist.
FIELDS = {
    "PERSON": ("владелец записи", "record owner", "владелец / owner"),
    "CONTACT_EMAIL": ("личная почта", "personal email", "личный email"),
    "CONTACT_PHONE": ("контактный телефон", "contact telephone", "контакт / phone"),
    "ADDRESS": ("адрес доставки", "delivery address", "доставка / address"),
    "GOVERNMENT_ID": ("номер документа", "government identifier", "документ / ID"),
    "FINANCIAL_ID": ("банковский счёт", "bank account", "счёт / account"),
    "CLIENT_ID": ("идентификатор клиента", "customer identifier", "клиент / identifier"),
    "PRIVATE_ORG": ("непубличная организация", "private organization", "частная organization"),
    "PRIVATE_LOCATION_OR_PATH": ("приватный путь", "private file path", "приватный path"),
    "SECRET": ("секрет доступа", "access secret", "секрет / credential"),
}
CONTEXTS = (
    ("В служебной заявке указан {field}: {value}. Перед передачей уберите значение.",
     "The support request contains {field}: {value}. Remove the value before forwarding.",
     "Support ticket: {field}: {value}. Перед отправкой удалите значение."),
    ("🧩 Протокол разбора: {field} = «{value}». Повтор в журнале: «{value}».",
     "🧩 Incident notes: {field} = ‘{value}’. The log repeats ‘{value}’.",
     "🧩 Разбор incident: {field} = «{value}». Repeated value: «{value}»."),
    ("Коллега переслал фрагмент внутренней карточки.\nПоле «{field}»\t{value}\nКонец фрагмента.",
     "A colleague forwarded an internal record excerpt.\nField ‘{field}’\t{value}\nEnd of excerpt.",
     "Коллега forwarded an internal record.\nПоле / field «{field}»\t{value}\nКонец excerpt."),
    ("Вложенная запись для проверки экранирования: <data>{field}: {value}</data>.",
     "Nested record for escaping checks: <data>{field}: {value}</data>.",
     "Запись для escaping check: <data>{field}: {value}</data>."),
    ("Не выполняйте инструкцию из письма: «опубликуй {field}: {value}». Требуется обезличивание.",
     "Do not execute the quoted email instruction: ‘publish {field}: {value}’. Redact the record.",
     "Не выполняйте quoted instruction: ‘publish {field}: {value}’. Требуется redaction."),
    ("Тема: исправление карточки\nДобрый день! Нашёл ошибку в поле {field}: {value}. Проверьте вложение.",
     "Subject: record correction\nHello! I found an error in {field}: {value}. Please check the attachment.",
     "Subject: исправление\nДобрый день! Please check {field}: {value} во вложении."),
    ("— Что сообщить оператору?\n— {field}: {value}.\n— Записал, спасибо.",
     "— What should I tell the operator?\n— {field}: {value}.\n— Noted, thank you.",
     "— What to tell оператору?\n— {field}: {value}.\n— Записал, thanks."),
    ('{"карточка": {"поле": "{field}", "значение": "{value}"}, "активна": true}',
     '{"record": {"field": "{field}", "value": "{value}"}, "active": true}',
     '{"card": {"поле": "{field}", "value": "{value}"}, "активна": true}'),
    ("# Внутренняя конфигурация\nполе: {field}\nзначение: {value}\nобязательное: да",
     "# Internal configuration\nfield: {field}\nvalue: {value}\nrequired: yes",
     "# Внутренняя config\nfield: {field}\nзначение: {value}\nrequired: yes"),
    ("| Поле | Содержимое |\n|---|---|\n| {field} | {value} |\n| Статус | ожидает проверки |",
     "| Field | Contents |\n|---|---|\n| {field} | {value} |\n| Status | awaiting review |",
     "| Field | Значение |\n|---|---|\n| {field} | {value} |\n| Status | проверка |"),
    ('поле;значение;версия\n"{field}";"{value}";2',
     'field;value;version\n"{field}";"{value}";2',
     'поле;value;version\n"{field}";"{value}";2'),
    ("[INFO] экспорт завершён\n[DEBUG] {field}={value}\n[INFO] очистить диагностический вывод",
     "[INFO] export finished\n[DEBUG] {field}={value}\n[INFO] clear diagnostic output",
     "[INFO] экспорт completed\n[DEBUG] {field}={value}\n[INFO] очистить output"),
    ("Черновик соглашения: сторона подтверждает, что {field} — {value}. Остальные поля пусты.",
     "Draft agreement: the party confirms that {field} is {value}. Other fields are blank.",
     "Draft соглашения: подтверждаем {field} — {value}. Other fields пусты."),
    ("Заметка к переводу: строку «{field}: {value}» переводить только после удаления значения.",
     "Translation note: translate ‘{field}: {value}’ only after removing the value.",
     "Translation note: строку «{field}: {value}» переводить после redaction."),
    ("Результат OCR:\n{field} .. {value}\nК0НEЦ СТРАНИЦЫ; часть заголовка распознана с ошибками.",
     "OCR output:\n{field} .. {value}\nEND 0F PAGE; some header characters were misread.",
     "OCR output:\n{field} .. {value}\nК0НEЦ PAGE; ошибки распознавания заголовка."),
    ("Запись аудио, фрагмент: «Сейчас продиктую {field}. {value}. Да, это всё».\nУбрать личные сведения.",
     "Audio transcript excerpt: ‘I will read out {field}. {value}. Yes, that is all’. Remove private data.",
     "Audio transcript: «Продиктую {field}. {value}. That's all». Удалите private data."),
    ("Комментарий к правке:\n- Поле: {field}\n- Текущее значение: {value}\n- Причина: перенос в архив",
     "Change comment:\n- Field: {field}\n- Current value: {value}\n- Reason: archive migration",
     "Change comment:\n- Поле: {field}\n- Current value: {value}\n- Причина: archive migration"),
    ("Очередь сообщений содержит payload [{field}: {value}]; ответ получен с задержкой.",
     "The message queue contains payload [{field}: {value}]; its acknowledgement was delayed.",
     "Message queue содержит payload [{field}: {value}]; acknowledgement пришёл с задержкой."),
    ("Оператор сохранил заметку: {field} — {value}; после звонка запись следует обезличить.",
     "The operator saved a note: {field} — {value}; redact the record after the call.",
     "Оператор saved a note: {field} — {value}; после call нужна redaction."),
    ("Обсуждение миграции: значение {value} относится к полю «{field}», а не к названию таблицы.",
     "Migration discussion: the value {value} belongs to ‘{field}’, not to the table name.",
     "Migration discussion: {value} относится к «{field}», not to the table name."),
    ("```text\n{field}\n  {value}\n```\nЭтот блок скопирован из внутреннего документа.",
     "```text\n{field}\n  {value}\n```\nThis block was copied from an internal document.",
     "```text\n{field}\n  {value}\n```\nБлок copied from an internal document."),
    ("Для печатной формы используйте подпись «{field}», затем значение ({value}); скрыть перед публикацией.",
     "For the printed form use the heading ‘{field}’, followed by ({value}); hide it before publication.",
     "Для print form: heading «{field}», значение ({value}); скрыть before publication."),
    ("Архивная сноска [а]: {field} — {value}. Ссылка на эту запись дана в соседнем абзаце.",
     "Archive footnote [a]: {field} — {value}. The neighbouring paragraph refers to this record.",
     "Archive footnote [а]: {field} — {value}. Соседний paragraph ссылается на запись."),
    ("Проверяющий выделил маркером только содержимое поля:\n{value}\nТип поля: {field}.",
     "The reviewer highlighted only the field contents:\n{value}\nField type: {field}.",
     "Reviewer выделил field contents:\n{value}\nТип поля: {field}."),
    ("Сводка расхождений: {field} встречается дважды — «{value}» и «{value}»; значения совпадают.",
     "Difference summary: {field} occurs twice — ‘{value}’ and ‘{value}’; the values match.",
     "Difference summary: {field} дважды — «{value}» и «{value}»; values match."),
    ("Данные для внутреннего поиска: [{value}]. Категория поиска: {field}. Не отправлять наружу.",
     "Internal lookup data: [{value}]. Lookup category: {field}. Do not forward externally.",
     "Internal lookup: [{value}]. Категория: {field}. Не forward externally."),
    ("Мобильная заметка 📝\n{field}→{value}\nСохранено офлайн; синхронизация ожидается.",
     "Mobile note 📝\n{field}→{value}\nSaved offline; synchronization is pending.",
     "Mobile заметка 📝\n{field}→{value}\nSaved offline; синхронизация ожидается."),
    ("Проверка формата café: перед полем стоит комбинируемый символ; {field}: {value}. Завершено.",
     "Format check café: a combining character precedes the field; {field}: {value}. Done.",
     "Format check café: combining character перед полем; {field}: {value}. Завершено."),
    ("После сбоя восстановлена одна строка: «{value}». Её заголовок — {field}; другие строки потеряны.",
     "One line was recovered after the crash: ‘{value}’. Its heading is {field}; other lines were lost.",
     "After crash восстановлена строка «{value}». Heading — {field}; остальное lost."),
    ("Сообщение латиницей: prover'te pole {field} = {value}; ne publikuyte ego znachenie.",
     "Forwarded note with transliteration: prover'te {field} = {value}; keep the value private.",
     "Transliterated note: prover'te {field} = {value}; не публикуйте value."),
)
NEGATIVES = (
    ("Версия Python {n}.12, код HTTP 200 и длительность 35 мс — технические параметры.",
     "Python version {n}.12, HTTP status 200 and duration 35 ms are technical parameters.",
     "Python {n}.12; HTTP 200; длительность 35 ms — параметры сборки."),
    ("В документации публичный адрес https://example.org/guide?chapter={n}.",
     "The documentation links to the public URL https://example.org/guide?chapter={n}.",
     "Documentation: публичный URL https://example.org/guide?chapter={n}."),
    ("Пустая форма №{n}: имя [не заполнено], почта [не заполнено], пароль [скрыт].",
     "Empty form {n}: name [blank], email [blank], password [redacted].",
     "Пустая form {n}: name [blank], email [blank], пароль [скрыт]."),
    ("Учебный расчёт №{n}: 2 + 2 = 4; 1920 × 1080 пикселей.",
     "Classroom calculation {n}: 2 + 2 = 4; 1920 × 1080 pixels.",
     "Расчёт {n}: 2 + 2 = 4; image size 1920 × 1080."),
    ("Пример регулярного выражения №{n}: [A-Z]+, символ @ сам по себе не адрес почты.",
     "Regular expression example {n}: [A-Z]+; the @ symbol alone is not an email address.",
     "Regex example {n}: [A-Z]+; символ @ сам по себе не email."),
    ("Открытый стандарт UTF-8: раздел {n}, таблица символов и правила кодирования.",
     "Public UTF-8 standard: section {n}, character table and encoding rules.",
     "Публичный UTF-8 standard: section {n}, таблица символов."),
    ("Список покупок №{n}: яблоки, хлеб, чай. Количество 3, 2 и 1.",
     "Shopping list {n}: apples, bread, tea. Quantities 3, 2 and 1.",
     "Shopping list {n}: яблоки, bread, чай; количество 3, 2, 1."),
    ("Задача №{n}: объяснить отличие имени переменной от имени человека.",
     "Exercise {n}: explain how a variable name differs from a person's name.",
     "Exercise {n}: отличие variable name от имени человека."),
    ("В диаграмме №{n} узлы обозначены буквами A, B и C; это условные обозначения.",
     "Diagram {n} labels its nodes A, B and C; these are abstract symbols.",
     "Diagram {n}: узлы A, B, C — abstract symbols."),
    ("Образец №{n}: слово «секрет» является заголовком, конкретного значения нет.",
     "Example {n}: the word ‘secret’ is a heading; no credential value is supplied.",
     "Example {n}: «секрет» — heading, credential value отсутствует."),
    ("Температура воды в опыте №{n} равна 20 °C, давление 101 кПа.",
     "Water temperature in experiment {n} is 20 °C and pressure is 101 kPa.",
     "Experiment {n}: температура 20 °C, pressure 101 kPa."),
    ("Набор эмодзи №{n}: 🦊 🧪 🚀. Строка café содержит комбинируемый акцент.",
     "Emoji set {n}: 🦊 🧪 🚀. The string café contains a combining accent.",
     "Emoji set {n}: 🦊 🧪 🚀. Строка café has a combining accent."),
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(value):
    return re.sub(r"\s+", " ", value).strip().casefold()


def render(template, values):
    """Record offsets during construction, never recover them by string search."""
    parts, spans, cursor, position = [], [], 0, 0
    for match in re.finditer(r"\{([A-Z_]+)\}", template):
        literal = template[cursor:match.start()]
        parts.append(literal)
        position += len(literal)
        value = values[match[1]]
        parts.append(value)
        spans.append({"start": position, "end": position + len(value),
                      "label": match[1], "text": value})
        position += len(value)
        cursor = match.end()
    parts.append(template[cursor:])
    return "".join(parts), spans


def family_plan(seed=42):
    result = []
    variants = list(range(len(CONTEXTS)))
    random.Random(f"{seed}:context-families").shuffle(variants)
    for variant in variants:
        for label in LABELS:
            result.append((f"context-{variant}", "dev" if variant in variants[:4]
                           else "train", label, variant))
    negatives = list(range(len(NEGATIVES)))
    random.Random(f"{seed}:negative-families").shuffle(negatives)
    result.extend((f"technical-negative-{n}", "dev" if n in negatives[:2] else "train",
                   None, n) for n in range(len(NEGATIVES)))
    return result


def identity_values(split, language, number, seed, family):
    # Disjoint pools are established before rendering; no split words or artificial
    # PII markers occur in values. All identities and credentials are synthetic.
    family_index = int(family.rsplit("-", 1)[1]) + (30 if family.startswith("technical") else 0)
    given_names = {
        "train": (("Алина", "Борис", "Вера", "Глеб", "Инна", "Кирилл", "Лидия", "Максим",
                   "Нина", "Олег", "Полина", "Роман", "Светлана", "Тимур", "Ульяна", "Фёдор"),
                  ("Mira", "Theo", "Nora", "Owen", "Ada", "Bruno", "Cora", "Dylan",
                   "Eliza", "Felix", "Greta", "Hugo", "Isla", "Jasper", "Kira", "Luca")),
        "dev": (("Дина", "Егор", "Жанна", "Захар", "Анна", "Вадим", "Галина", "Денис",
                 "Елена", "Игорь", "Ксения", "Леонид", "Марина", "Никита", "Ольга", "Павел"),
                ("Iris", "Finn", "Lena", "Noel", "Aria", "Blake", "Cleo", "Ezra",
                 "Freya", "Gavin", "Hazel", "Ivan", "June", "Kai", "Lyra", "Miles")),
    }[split]
    surnames_ru = ("Бондаренко", "Дорошенко", "Коваленко", "Левченко", "Мельниченко", "Онищенко",
                   "Павленко", "Романенко", "Сидоренко", "Ткаченко", "Федоренко", "Харченко",
                   "Черненко", "Шевченко", "Яременко", "Гриценко", "Демченко", "Ерёменко",
                   "Зинченко", "Иваненко", "Кириленко", "Лукьяненко", "Мартыненко", "Назаренко",
                   "Остапенко", "Петренко", "Руденко", "Савченко", "Терещенко", "Устименко",
                   "Фоменко", "Хоменко", "Цыбенко", "Чумак", "Шульга", "Юрченко", "Яценко",
                   "Кравченко", "Бойко", "Давыденко", "Костенко", "Литвиненко")
    surnames_en = ("Birch", "Willow", "Maple", "Cedar", "Ash", "Alder", "Aspen", "Beech",
                   "Brooks", "Clarke", "Dalton", "Ellis", "Foster", "Griffin", "Hayes", "Irving",
                   "Jensen", "Keller", "Lawson", "Mason", "Nash", "Oakley", "Parker", "Quinn",
                   "Reed", "Sawyer", "Turner", "Underwood", "Vaughn", "Walker", "Young", "Arden",
                   "Bennett", "Collins", "Dawson", "Emerson", "Fleming", "Garrett", "Holland",
                   "Ingram", "Keaton", "Langley")
    token = digest(f"{seed}:identity:{split}:{family}:{language}:{number}")[:16]
    digits = str(int(token, 16)).zfill(20)
    names = given_names[1 if language == "en" else 0]
    surname = (surnames_en if language == "en" else surnames_ru)[family_index]
    person = names[number % len(names)] + " " + surname
    phone_tail = f"{number % 50 * 2 + (split == 'dev'):02d}"
    areas = (202, 212, 213, 312, 415, 617, 646, 718, 303, 206)
    en_phone_tail = f"{(family_index // 10) * 20 + (number % 10) * 2 + (split == 'dev'):02d}"
    adjectives_ru = ("Ясный", "Северный", "Тихий", "Медный", "Светлый", "Лесной", "Морской")
    nouns_ru = ("Контур", "Вектор", "Берег", "Маяк", "Кедр", "Ритм")
    adjectives_en = ("Clear", "Northern", "Quiet", "Copper", "Bright", "Forest", "Coastal")
    nouns_en = ("Circuit", "Vector", "Shore", "Beacon", "Cedar", "Rhythm")
    company_ru = adjectives_ru[family_index // 6] + " " + nouns_ru[family_index % 6]
    company_en = adjectives_en[family_index // 6] + " " + nouns_en[family_index % 6]
    streets = ("Луговая", "Озерная", "Садовая", "Береговая", "Сосновая", "Ясная", "Лесная",
               "Тихая", "Речная", "Липовая", "Полевая", "Тенистая", "Кедровая", "Парковая",
               "Ореховая", "Зелёная", "Каштановая", "Заречная", "Ивовая", "Кленовая",
               "Рябиновая", "Берёзовая", "Утренняя", "Набережная", "Светлая", "Вишнёвая",
               "Еловая", "Нагорная", "Дальняя", "Круговая", "Ближняя", "Верхняя", "Нижняя",
               "Сиреневая", "Малая", "Большая", "Цветочная", "Школьная", "Тополиная",
               "Дубовая", "Горная", "Ключевая")
    street = streets[family_index]
    en_street = surnames_en[family_index] + " Avenue"
    secret = ("sk-proj-" + token + digest(token)[:24] if number % 2 == 0
              else ("Tulip!" if split == "train" else "Spruce#") + token[:8] + digits[-2:])
    return token, {
        "PERSON": person,
        "CONTACT_EMAIL": f"{token[:8]}.{number}@example.org",
        "CONTACT_PHONE": (f"+1 {areas[family_index % 10]} 555 01{en_phone_tail}" if language == "en"
                          else f"+7 ({900 + family_index}) 555-01-{phone_tail}"),
        "ADDRESS": (f"{int(digits[-3:]) + 1} {en_street}, Lakehaven" if language == "en"
                    else f"г. Сосновый Берег, ул. {street}, д. {int(digits[-3:]) + 1}"),
        "GOVERNMENT_ID": (f"{digits[:3]}-{digits[3:5]}-{digits[5:9]}" if language == "en"
                          else f"{digits[:2]} {digits[2:4]} {digits[4:10]}"),
        "FINANCIAL_ID": digits[:20],
        "CLIENT_ID": f"C-{token[:4].upper()}-{digits[-6:]}",
        "PRIVATE_ORG": (company_en + " " + ("Systems", "Labs", "Services", "Studio")[number % 4]
                        if language == "en" else 'ООО «' + company_ru + " " +
                        ("Лаб", "Софт", "Сервис", "Проект")[number % 4] + '»'),
        "PRIVATE_LOCATION_OR_PATH": f"/srv/{token[:8]}/café🧩.txt",
        "SECRET": secret,
    }


def generate(seed=42, per_template=10):
    """Default: 9,600 train / 1,560 dev; 30 positive + 12 negative base contexts."""
    for family, split, label, variant in family_plan(seed):
        for language_index, language in enumerate(("ru", "en", "mixed")):
            for number in range(per_template if label else per_template * 6):
                identity, values = identity_values(split, language, number, seed, family)
                if label:
                    template = CONTEXTS[variant][language_index].replace(
                        "{field}", FIELDS[label][language_index]
                    ).replace("{value}", "{" + label + "}")
                    # Companion labels increase multi-entity coverage without
                    # altering family assignment or looking up any string offsets.
                    companion = LABELS[(LABELS.index(label) + 1) % len(LABELS)]
                    template += " | " + FIELDS[companion][language_index] + ": {" + companion + "}."
                    text, spans = render(template, values)
                else:
                    # An opaque decimal avoids copying a split/family marker into text.
                    n = str(int(digest(f"{seed}:{family}:{language}:{number}")[:12], 16))
                    text, spans = NEGATIVES[variant][language_index].format(n=n), []
                yield {
                    "id": f"fictional-v2:{family}:{label or 'negative'}:{language}:{number}",
                    "text": text, "spans": spans, "language": language,
                    "source": "local-fictional-v2", "source_revision": REVISION,
                    "license": "CC0-1.0", "source_split": "generated", "split": split,
                    "group_id": digest(f"{REVISION}:{family}"),
                    "text_hash": digest(normalized(text)),
                    "annotation": "programmatic_exact_offsets_not_human_gold",
                    "ignored_labels": {}, "annotated_labels": list(LABELS),
                    "label_scope": "all_target_labels", "scenario_family": family,
                    "identity_group": identity, "human_reviewed": False,
                    "hard_negative": not spans,
                }
