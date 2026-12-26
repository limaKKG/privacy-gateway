import argparse
import ast
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def supported_labels():
    from privacy_gateway.research.sources import TRAIN_LABELS

    return TRAIN_LABELS


TRAIN_LABELS = supported_labels()

SOURCE = "synthetic-codex-masking-v1"
DEFAULT = ROOT / "runs/codex-study/data"
SEED = 41321
FAMILIES = {
    "train": [
        (
            "parcel",
            "Preserve the order of the parcel labels",
            "Сохрани порядок накладных",
            """def parcel_labels(parcel):
    return list(dict.fromkeys([parcel, @, @]))""",
        ),
        (
            "invoice",
            "Explain why the invoice footer disappears",
            "Разберись, почему пропадает подпись счёта",
            """class Invoice:
    recipient = @
    def footer(self):
        return self.recipient.strip() or 'pending'""",
        ),
        (
            "clinic",
            "Test the visit queue when no slots remain",
            "Проверь очередь при отсутствии свободной записи",
            """from collections import deque
visits = deque([@])
next_visit = visits.popleft() if visits else None""",
        ),
        (
            "warehouse",
            "Handle absent bins in the stock lookup",
            "Учти пустые ячейки при поиске остатков",
            """def locate_bin(stock, owner=@):
    for aisle, values in stock.items():
        if owner in values:
            return aisle
    return None""",
        ),
        (
            "billing",
            "Review the retry cap for billing exports",
            "Проверь лимит повторных выгрузок начислений",
            """def export_bill(send):
    for retry in range(3):
        if send(@):
            break
    else:
        raise TimeoutError('export failed')""",
        ),
        (
            "manual",
            "Make manual indexing insensitive to case",
            "Убери зависимость индекса инструкций от регистра",
            """def index_manual(words):
    return {word.casefold(): @ for word in words if word}""",
        ),
        (
            "ticket",
            "Make ticket assignment reproducible",
            "Сделай назначение заявок воспроизводимым",
            """import hashlib
def ticket_bucket(n):
    payload = @.encode()
    return int(hashlib.sha256(payload).hexdigest(), 16) % n""",
        ),
        (
            "inventory",
            "Avoid mutating the caller's device list",
            "Не меняй исходный список устройств",
            """def link_device(devices):
    devices.append(@)
    devices.sort()
    return devices""",
        ),
        (
            "recruiting",
            "Add a test for a cancelled interview",
            "Добавь проверку отмены собеседования",
            """async def schedule_interview(calendar):
    slot = await calendar.lookup(@)
    if slot:
        await calendar.reserve(slot)""",
        ),
        (
            "lease",
            "Round-trip the lease entry through JSON",
            "Проверь сохранение аренды и чтение из JSON",
            """import json
lease = dict(holder=@, active=True)
encoded = json.dumps(lease, ensure_ascii=False)""",
        ),
        (
            "catalog",
            "Identify duplicates in the book catalog",
            "Найди дубли в книжном каталоге",
            """from collections import Counter
def count_editions(rows):
    counts = Counter(rows)
    return counts.get(@, 0)""",
        ),
        (
            "events",
            "Reject empty conference registrations",
            "Отклоняй пустые регистрации на конференцию",
            """def register(attendee=@):
    if not attendee:
        raise ValueError('missing attendee')
    return attendee.title()""",
        ),
        (
            "claims",
            "Keep the original insurance claim during migration",
            "Сохрани оригинал страхового обращения при миграции",
            """from dataclasses import dataclass
§dataclass(frozen=True)
class Claim:
    owner: str = @
    closed: bool = False""",
        ),
        (
            "build",
            "Check the build artifact filter for false matches",
            "Проверь ложные совпадения фильтра артефактов сборки",
            """import re
artifact_pattern = re.compile(re.escape(@), re.IGNORECASE)
def accept(name):
    return bool(artifact_pattern.search(name))""",
        ),
        (
            "roster",
            "Replace the recursive shift search",
            "Замени рекурсивный поиск смен",
            """def find_shift(entries):
    if not entries:
        return -1
    return 0 if entries[0] == @ else 1 + find_shift(entries[1:])""",
        ),
        (
            "survey",
            "Escape spreadsheet separators in survey responses",
            "Экранируй разделители в ответах анкеты",
            """import csv
def save_response(stream):
    writer = csv.writer(stream, delimiter=';')
    writer.writerow([@, 42])""",
        ),
        (
            "workshop",
            "Fix the workshop attendance cache",
            "Исправь кеш участников семинара",
            """from functools import lru_cache
@lru_cache(maxsize=32)
def badge(number):
    return @ + '-' + str(number)""".replace("@lru_cache", "§lru_cache"),
        ),
        (
            "hotel",
            "Preserve reservations with a missing checkout date",
            "Сохрани бронирования без даты выезда",
            """bookings = [(@, None)]
active = [owner for owner, checkout in bookings if checkout is None]""",
        ),
        (
            "dispute",
            "Stop dropping the first item from the dispute stream",
            "Не теряй первый элемент потока претензий",
            """def follow_disputes(source):
    yield @
    yield from iter(source)""",
        ),
        (
            "translation",
            "Review fallback behavior for untranslated messages",
            "Проверь обработку сообщений без перевода",
            """from string import Template
notice = Template('Requested by $sender')
rendered = notice.safe_substitute(sender=@)""",
        ),
    ],
    "dev": [
        (
            "freight",
            "Explain the inconsistent freight checkpoint sequence",
            "Объясни рассинхронизацию контрольных точек груза",
            """from itertools import chain
def checkpoints(trail):
    return tuple(chain(trail, (@,)))""",
        ),
        (
            "archive",
            "Avoid losing metadata on archive extraction",
            "Устрани потерю метаданных при распаковке архива",
            """from contextlib import contextmanager
@contextmanager
def archive_entry(cache):
    try:
        yield cache[@]
    finally:
        cache.clear()""".replace("@contextmanager", "§contextmanager"),
        ),
        (
            "payroll",
            "Verify how payroll handles unrecognized departments",
            "Проверь расчёт зарплат для неизвестных отделов",
            """def department(value):
    match value:
        case {'team': name}:
            return name
        case _:
            return @""",
        ),
        (
            "support",
            "Reproduce a stale conversation lookup after a timeout",
            "Воспроизведи чтение старого диалога после таймаута",
            """def conversation(store):
    try:
        return store.pop(@)
    except KeyError as exc:
        raise LookupError('expired') from exc""",
        ),
        (
            "notary",
            "Simplify the validation of document witnesses",
            "Упрости проверку свидетелей в документах",
            """def has_witness(entries):
    return any(key.strip() == @ for key in entries)""",
        ),
        (
            "fleets",
            "Diagnose fleet telemetry serialization for non-ASCII values",
            "Исследуй сериализацию телеметрии автопарка с кириллицей",
            """from urllib.parse import urlencode
def telemetry(vehicle):
    return urlencode([('unit', vehicle), ('group', @)])""",
        ),
        (
            "registry",
            "Add pagination without skipping registry records",
            "При разбиении на страницы не пропускай записи реестра",
            """def registry_page(entries, limit):
    cursor = 0
    while cursor < len(entries) and entries[cursor] != @:
        cursor += 1
    return entries[cursor:cursor + limit]""",
        ),
        (
            "auction",
            "Resolve tied auction bids consistently",
            "Устрани неоднозначность одинаковых ставок на торгах",
            """def winner(bids):
    return max(bids, key=lambda row: (row[0], row[1] == @), default=None)""",
        ),
        (
            "enrollment",
            "Isolate student enrollment data between requests",
            "Изолируй данные зачисления студентов между запросами",
            """from contextvars import ContextVar
student = ContextVar('student', default=@)
def current_student():
    return student.get()""",
        ),
        (
            "bakery",
            "Investigate the empty production batch in the bakery report",
            "Найди причину пустой партии в отчёте пекарни",
            """from typing import NamedTuple
class Batch(NamedTuple):
    operator: str
    pieces: int
last_batch = Batch(@, 0)""",
        ),
        (
            "research",
            "Bound memory used by experiment logs",
            "Ограничь расход памяти на журналы эксперимента",
            """def compact_log(lines):
    return next((line for line in reversed(lines) if @ in line), '')""",
        ),
        (
            "licensing",
            "Reproduce the license renewal race",
            "Воспроизведи гонку при продлении лицензии",
            """import asyncio
async def renew(backend):
    async with asyncio.timeout(5):
        return await backend.extend(subject=@)""",
        ),
    ],
}

SOURCES = {
    "train": [
        (
            (
                "These values came from a live customer session.",
                "Значения взяты из рабочего сеанса клиента.",
            ),
            (
                "These values came from the published workshop example.",
                "Значения взяты из опубликованного примера семинара.",
            ),
        ),
        (
            (
                "This is an unedited production incident report.",
                "Это исходный отчёт о сбое в продакшене.",
            ),
            (
                "This is the fictional report from our public tutorial.",
                "Это выдуманный отчёт из открытого учебника.",
            ),
        ),
        (
            (
                "I copied this record from an employee's workspace.",
                "Я скопировал запись из рабочего пространства сотрудника.",
            ),
            (
                "I copied this record from the release's example dataset.",
                "Я скопировал запись из демонстрационного набора релиза.",
            ),
        ),
        (
            (
                "The record below belongs to a subscriber in our database.",
                "Запись принадлежит подписчику из нашей базы.",
            ),
            (
                "The record below belongs to an invented character in the guide.",
                "Запись относится к вымышленному персонажу руководства.",
            ),
        ),
        (
            (
                "The team reproduced this on the tenant's own machine.",
                "Команда воспроизвела сбой на машине заказчика.",
            ),
            (
                "The team reproduced this using the public sandbox fixture.",
                "Команда воспроизвела сбой на открытом стенде с учебными данными.",
            ),
        ),
    ],
    "dev": [
        (
            (
                "This snapshot was captured while handling an actual support case.",
                "Снимок получен при разборе настоящего обращения.",
            ),
            (
                "The onboarding course distributes this mock snapshot to everyone.",
                "Этот учебный снимок распространяют в курсе для новичков.",
            ),
        ),
        (
            (
                "Our on-call engineer exported the account details before rollback.",
                "Перед откатом дежурный выгрузил сведения из учётной записи.",
            ),
            (
                "The documentation authors invented these account details for readers.",
                "Авторы документации придумали сведения об аккаунте для читателей.",
            ),
        ),
        (
            (
                "We traced this to a contractor's current installation.",
                "Мы отследили проблему до действующей установки подрядчика.",
            ),
            (
                "We traced this to a made-up installation in the shared walkthrough.",
                "Мы отследили проблему до выдуманной установки из общедоступного разбора.",
            ),
        ),
        (
            (
                "The attached data describes an active agreement with a partner.",
                "Данные относятся к действующему договору с партнёром.",
            ),
            (
                "The attached data describes a sample agreement on the training website.",
                "Данные относятся к образцу договора на учебном сайте.",
            ),
        ),
    ],
}
NOTES = {
    "train": [
        ("Check the old value first", "Сначала проверь старое значение"),
        ("Keep line endings", "Сохрани переводы строк"),
        ("Seen after the restart", "Обнаружено после перезапуска"),
        ("Compare with the previous run", "Сравни с прошлым запуском"),
    ],
    "dev": [
        ("Review the latest trace", "Изучи свежую трассировку"),
        ("Do not change the interface", "Не меняй интерфейс"),
        ("Intermittent on Linux", "Иногда проявляется на Linux"),
        ("Use the original encoding", "Используй исходную кодировку"),
    ],
}
ROOTS = {
    "train": ["/home", "/srv/customers", "/Users", "/mnt/clients", r"C:\Users"],
    "dev": [
        "/data/tenants",
        "/opt/internal",
        "/var/lib/workspaces",
        "/Volumes/projects",
        r"D:\Profiles",
    ],
}
LAYOUTS = {
    "train": [
        "{task}. {origin}\n{block}\n{footer}",
        "{origin}\nprevious message: {footer}\n{block}\n{task}.",
        "{task}.\n$ python -m {domain}\n{footer}\n{origin}\n{block}",
        "Earlier request → {origin}\nIDE buffer:\n{block}\nrun: {footer}\n{task}.",
    ],
    "dev": [
        "{block}\n{task}. {origin}\nLast observation → {footer}",
        "history[0] {origin}\nhistory[1] {task}.\n<source>\n{block}\n</source>\n{footer}",
        "tool_result({domain}.py)\n{footer}\n---\n{block}\n{origin} {task}.",
        "{footer}\n\n{task}.\n{block}\n\n{origin}",
    ],
}
ROLES = ["user", "history", "tool", "user"]
FIELDS = (
    "PERSON",
    "CONTACT_EMAIL",
    "CONTACT_PHONE",
    "ADDRESS",
    "GOVERNMENT_ID",
    "FINANCIAL_ID",
    "CLIENT_ID",
    "PRIVATE_ORG",
    "PRIVATE_LOCATION_OR_PATH",
)
KEYS = (
    "owner",
    "contact",
    "callback",
    "destination",
    "document",
    "ledger",
    "reference",
    "supplier",
    "location",
)


def identity(split, group, index):
    h = hashlib.sha256(group.encode()).hexdigest()
    letters = "".join(chr(97 + int(v, 16)) for v in h)
    nonce = h[:12]
    name = letters[:5].title() + " " + letters[5:13].title()
    n = int(h[:13], 16)
    root = ROOTS[split][index % 5]
    tail = f"{letters[3:11]}/{['cache', 'журналы', 'café', 'daily reports', '🧩backup'][index % 5]}/{nonce}.py"
    path = root + ("/" + tail).replace("/", "\\" if ":" in root else "/")
    phone = f"+1 ({210 + n % 670}) 555-01{(n // 1000) % 100:02d}"
    return [
        name,
        f"{letters[:6]}.{nonce[:4]}@{letters[6:10]}.invalid",
        phone,
        f"{11 + n % 180} {letters[:9].title()} Street, {letters[9:17].title()}",
        f"ZX-{n % 1000000000:09d}",
        f"XX{n % 100:02d} {n % 10**13:013d}",
        f"{letters[2:5].upper()}-{nonce[:7]}",
        letters[4:12].title() + " " + ["Systems", "Works", "Studio", "Labs"][index % 4],
        path,
        ["sk-test-", "pat_mock_", "svc_demo.", "devtok_"][index % 4] + h[20:48],
    ]


def masks(text, values):
    spans = []
    for surface, label in values:
        for m in re.finditer(re.escape(surface), text):
            spans.append(dict(start=m.start(), end=m.end(), label=label))
    return sorted(spans, key=lambda s: s["start"])


def generate(split):
    rows = []
    for j, (domain, en, ru, template) in enumerate(FAMILIES[split]):
        for i in range(12 if split == "train" else 5):
            person = hashlib.sha256(f"{SEED}-{domain}-{i}".encode()).hexdigest()[:16]
            group = f"{domain}.{person}"
            rng = random.Random(group)
            fields = identity(split, group, j + i)
            chosen = list(range(len(FIELDS)))
            rng.shuffle(chosen)
            if i % 2 == 0:
                chosen.remove(8)
                chosen.insert(0, 8)
            for pair in range(2):
                primary, secondary, third = chosen[pair * 3 : pair * 3 + 3]
                if pair and i % 3 == 0:
                    third = 8
                if third in {primary, secondary}:
                    third = chosen[-1]
                channel = (j + i + pair) % 4
                context = rng.choice(SOURCES[split])
                note = rng.choice(NOTES[split])
                library = rng.choice(["pytest", "numpy", "sqlite3", "requests", "ruff", "pydantic"])
                benign = rng.choice(
                    ["docs/index.md", "LICENSE", "src/main.py", "CONTRIBUTING.md", "README.md"]
                )
                build = hashlib.sha256(f"ref-{group}-{pair}".encode()).hexdigest()[:8]
                main = template.replace(
                    "@", ("r" if "\\" in fields[primary] else "") + "'" + fields[primary] + "'"
                ).replace("§", "@")
                slot = f"{KEYS[secondary]}={fields[secondary]}"
                trace = f"{KEYS[third]}={fields[third]}"
                if channel == 2:
                    trace = (
                        json.dumps({KEYS[third]: fields[third], "status": 200}, ensure_ascii=False)
                        if "\\" not in fields[third]
                        else trace
                    )
                if pair:
                    trace += (
                        "\n"
                        + [
                            "Authorization: Bearer ",
                            "api_key=",
                            "session_token: ",
                            "export ACCESS_TOKEN=",
                        ][(i + j) % 4]
                        + fields[-1]
                    )
                footer = f"{library} | {benign} @ {build}\n{trace}"
                for language in ("en", "ru", "mixed"):
                    task = ru if language == "ru" or (language == "mixed" and i % 2 == 0) else en
                    comment = note[int(language == "ru" or (language == "mixed" and i % 2 == 1))]
                    code = f"{chr(35)} {comment} | {slot}\n{main}"
                    block = "\x60\x60\x60python\n" + code + "\n\x60\x60\x60"
                    pair_id = f"{group}.{pair}.{language}"
                    for published in (False, True):
                        origin = context[int(published)][
                            int(language == "ru" or (language == "mixed" and j % 2 == 0))
                        ]
                        text = LAYOUTS[split][channel].format(
                            task=task, origin=origin, block=block, footer=footer, domain=domain
                        )
                        entities = [(fields[k], FIELDS[k]) for k in (primary, secondary, third)]
                        needed = [] if published else entities.copy()
                        if pair:
                            needed.append((fields[-1], "SECRET"))
                        uid = hashlib.sha256(text.encode()).hexdigest()[:24]
                        row = dict(
                            id=uid,
                            text=text,
                            spans=masks(text, needed),
                            language=language,
                            source=SOURCE,
                            split=split,
                            scenario_family=domain,
                            group_id=group,
                            template_id=domain + ".py",
                            identity_group=person,
                            role=ROLES[channel],
                            pair_id=pair_id,
                            code_language="python",
                            code=code,
                            label_scope="all_target_labels",
                            task_type="required_masking",
                        )
                        rows.append((row, origin, entities, published))
    random.Random(SEED).shuffle(rows)
    return rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def structure(code):
    tree = ast.parse(code)
    compile(tree, "snippet.py", "exec")
    for node in ast.walk(tree):
        for field in ("id", "arg", "name", "attr", "module", "asname"):
            if hasattr(node, field):
                setattr(node, field, "symbol")
        if isinstance(node, ast.Constant):
            node.value = type(node.value).__name__
    return ast.dump(tree)


def audit(all_rows):
    results = {}
    pools = {}
    for split, records in all_rows.items():
        rows = [entry[0] for entry in records]
        unique = {
            k: {r[k] for r in rows}
            for k in (
                "text",
                "id",
                "group_id",
                "template_id",
                "identity_group",
                "scenario_family",
                "pair_id",
                "code",
            )
        }
        unique["origin"] = {origin for _, origin, _, _ in records}
        unique["surfaces"] = {surface for _, _, entities, _ in records for surface, _ in entities}
        unique["structures"] = set()
        unique["layouts"] = set(LAYOUTS[split])
        unique["tasks"] = {task for _, en, ru, _ in FAMILIES[split] for task in (en, ru)}
        for key in ("text", "id"):
            require(len(unique[key]) == len(rows), "duplicate " + key)
        pairs = {}
        labels = Counter()
        for row, origin, entities, published in records:
            text = row["text"]
            require(row["split"] == split and row["code"] in text, "bad provenance")
            unique["structures"].add(structure(row["code"]))
            require(all(surface in text for surface, _ in entities), "absent source field")
            require(text.count(origin) == 1, "ambiguous context")
            pairs.setdefault(row["pair_id"], {})[published] = text.replace(origin, "<>")
            end = 0
            rendered = []
            for span in row["spans"]:
                a, b, label = span["start"], span["end"], span["label"]
                require(end <= a < b <= len(text) and label in TRAIN_LABELS, "invalid span")
                rendered.append((text[a:b], label))
                end = b
                labels[label] += 1
            secret = re.findall(r"(?:sk-test-|pat_mock_|svc_demo[.]|devtok_)[a-f0-9]{28}", text)
            require(
                secret == [s for s, kind in rendered if kind == "SECRET"], "credential mismatch"
            )
            unique["surfaces"].update(secret)
            expected = (
                Counter()
                if published
                else Counter({(s, kind): text.count(s) for s, kind in entities})
            )
            require(
                expected == Counter((s, kind) for s, kind in rendered if kind != "SECRET"),
                "policy mismatch",
            )
        require(
            len(pairs) * 2 == len(rows)
            and all(len(p) == 2 and p[True] == p[False] for p in pairs.values()),
            "unpaired contexts",
        )
        require(len(unique["structures"]) == len(FAMILIES[split]), "duplicated structure")
        require(set(labels) == set(TRAIN_LABELS), "missing label")
        pools[split] = unique
        results[split] = dict(
            documents=len(rows),
            empty=sum(not r["spans"] for r in rows),
            labels=labels,
            languages=Counter(r["language"] for r in rows),
            roles=Counter(r["role"] for r in rows),
            unique={k: len(v) for k, v in unique.items()},
        )
    results["cross_split_intersections"] = {
        key: len(values & pools["dev"][key]) for key, values in pools["train"].items()
    }
    require(not any(results["cross_split_intersections"].values()), "detected split overlap")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    records = {split: generate(split) for split in ("train", "dev")}
    results = audit(records)

    def serialize(obj):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"

    outputs = {
        split + ".jsonl": "".join(serialize(row) for row, *_ in values).encode()
        for split, values in records.items()
    }
    manifest = dict(
        source=SOURCE,
        seed=SEED,
        audit=results,
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sha256={k: hashlib.sha256(v).hexdigest() for k, v in outputs.items()},
    )
    outputs["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if not args.check:
        args.output.mkdir(exist_ok=False, parents=True)
        for key, data in outputs.items():
            (args.output / key).write_bytes(data)
    for key, data in outputs.items():
        require((args.output / key).read_bytes() == data, key + " differs from regenerated bytes")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
