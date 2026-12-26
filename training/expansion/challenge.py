import hashlib
import random
import re
import string
from textwrap import indent


def tasks(lines):
    return [line.split("|") for line in lines.strip().splitlines()]


TASKS = {
    "train": tasks("""
batch_upload|On retry the upload starts from row zero. Can we resume where it broke?|Повторная загрузка идёт с первой строки. Как продолжить с места сбоя?
list_images|The thumbnail grid sometimes repeats a tile. Is the page cursor wrong?|В галерее иногда дублируется миниатюра. Что с курсором страницы?
check_quota|What's charging the quota twice when I refresh?|При обновлении лимит списывается дважды, почему?
record_vote|Make a second vote from the same tab replace the first one.|Повторный голос из той же вкладки должен заменять первый.
copy_branch|Why does duplicating this branch lose its labels?|Почему при копировании ветки теряются метки?
publish_issue|I'd like a dry run for the release announcement.|Добавь пробный запуск публикации релиза.
flush_cache|Cache eviction blocks the caller. Suggest a small fix.|Очистка кеша блокирует вызов. Как исправить без большой переделки?
sync_files|Offline edits disappear on reconnect. Where do I start looking?|После подключения пропадают локальные правки. С чего начать?
post_reply|Can we hide the reply box until the discussion loads?|Не показывай поле ответа, пока не загрузится обсуждение.
launch_worker|A new worker stays idle for a minute. Help me profile startup.|Воркер после запуска минуту простаивает. Что замерить?
import_bills|Handle tabs inside quoted cells when importing invoices.|Учти табуляцию внутри кавычек при импорте счетов.
connect_device|The pairing dialog reappears after a successful connection.|После успешного подключения снова появляется окно сопряжения.
resolve_route|A trailing slash breaks routing. Any safe way to normalize it?|Слеш в конце ломает маршрутизацию. Как его аккуратно убрать?
close_ticket|Closing this ticket should also release the edit lock.|При закрытии тикета нужно снять блокировку правок.
restore_draft|Recover the unsent draft when the editor crashes.|Восстанови черновик после падения редактора.
plan_trip|Duration wraps to zero on overnight trips. Is it a timezone issue?|Ночная поездка длится ноль минут. Дело в часовом поясе?
send_digest|How do I suppress an empty daily summary?|Как пропускать отправку пустой сводки?
load_model|Can we share one model across requests without leaking state?|Можно ли загружать модель один раз и изолировать запросы?
append_metric|The dashboard loses the last point right before shutdown.|Перед остановкой на графике пропадает последняя точка.
open_room|First participant sees a blank room. Which event should trigger rendering?|Первый участник видит пустую комнату. Когда начинать отрисовку?
read_feed|I need stable ordering when two posts have the same timestamp.|Нужен стабильный порядок постов с одинаковым временем.
apply_coupon|Explain why the order total changes after I remove the coupon.|Объясни, почему после удаления купона меняется сумма заказа.
play_sample|Stop the previous preview when a different track starts.|Останови старое превью при выборе другого трека.
compile_theme|Changes to nested color variables do not reach the preview.|Изменения вложенных переменных цвета не попадают в предпросмотр.
build_index|Keep search available while we rebuild the index.|Оставь поиск доступным во время перестроения индекса.
replay_trace|The replay skips events without payloads. Can we preserve their timing?|При воспроизведении пропадают пустые события. Как сохранить интервалы?
issue_badge|Badge creation fails if the second line is blank.|Пропуск не создаётся, если вторая строка пустая.
render_chart|Why is the first axis label clipped on small screens?|Почему на узком экране обрезается первая подпись оси?
parse_notice|Keep line breaks when converting notifications to plain text.|Сохрани переносы при переводе уведомления в обычный текст.
refresh_map|Map markers jump when zooming. Help isolate the redraw.|Маркеры прыгают при масштабировании карты. Как найти лишнюю перерисовку?
resize_panel|Dragging the divider past halfway freezes the panel.|Панель зависает, если сдвинуть разделитель за середину.
run_report|The weekly report counts Sunday twice. Check the date range.|Недельный отчёт считает воскресенье дважды. Проверь диапазон дат.
print_label|Switch to the default printer if the configured queue is gone.|Если указанная очередь исчезла, выбери принтер по умолчанию.
update_stock|Tell me why cancellation restores only the first item.|Почему при отмене восстанавливается остаток только первой позиции?
open_stream|Backpressure kicks in too late on slow connections. How do I test it?|На медленном соединении очередь переполняется. Как это проверить?
save_patch|I want to save only the selected lines of the patch.|Хочу сохранить только выбранные строки патча.
"""),
    "dev": tasks("""
seek_video|Seeking backwards makes subtitles drift. How can I reproduce it reliably?|При перемотке назад съезжают субтитры. Как стабильно повторить?
parse_catalog|A blank category produces a phantom catalog entry.|Из-за пустой категории в каталоге появляется лишняя запись.
reorder_cards|After dragging, the board saves the old card order.|После перетаскивания доска сохраняет старый порядок карточек.
merge_dates|Calendar exceptions should override repeating events.|В календаре исключения должны иметь приоритет над повторяющимися событиями.
notify_owner|Avoid sending a second reminder after manual confirmation.|После ручного подтверждения не отправляй второе напоминание.
verify_bundle|One corrupt item aborts verification for the whole bundle. Split the result.|Один испорченный элемент прерывает проверку пакета. Раздели результаты.
reconcile_cart|Changing the currency clears the basket. Can we keep its contents?|При смене валюты корзина очищается. Можно сохранить товары?
move_folder|The tree still shows the old parent after the folder moves.|После перемещения папки дерево показывает старого родителя.
cancel_timer|Closing the modal leaves a timer running. Where do we dispose it?|После закрытия окна остаётся таймер. Где его остановить?
assign_seat|Two passengers can select the same seat. Trace the race.|Два пассажира выбирают одно место. Найди причину гонки.
lookup_word|The dictionary fails on words with combining marks.|Словарь не находит слова с комбинируемыми знаками.
stream_audio|Is there a cheaper way to detect silence between packets?|Как быстрее находить паузы между пакетами звука?
fetch_rates|When today's rate is missing, show the last trading day.|Если курса на сегодня нет, покажи последний торговый день.
pin_comment|Unpinning an archived comment still changes its sort order.|Если снять закрепление у архивного комментария, меняется порядок.
restore_tab|The second restored tab opens at the wrong scroll position.|Вторая восстановленная вкладка открывается с неверной прокруткой.
probe_sensor|Detect a dead sensor before the measurement loop starts.|Проверь датчик перед запуском цикла измерений.
spawn_task|How do I enforce a limit on parallel jobs across queues?|Как ограничить общее число параллельных задач в разных очередях?
validate_plan|Reject backwards milestones while preserving same-day milestones.|Отсеки этапы с датами в обратном порядке. Один день допустим.
fold_rows|A collapsed row becomes visible again on refresh.|После обновления свёрнутая строка опять видна.
format_receipt|Negative amounts break the alignment of the receipt.|Отрицательные суммы ломают выравнивание в чеке.
join_call|Muting the microphone also silences the other participant.|При отключении микрофона не слышно и собеседника.
list_shifts|The rota omits shifts that began before midnight.|График пропускает смены, которые начались до полуночи.
send_event|Send events in arrival order even during reconnects.|Отправляй события в порядке поступления даже при переподключении.
track_focus|The keyboard focus jumps back after each keystroke. Why?|После каждого нажатия фокус возвращается назад. Почему?
"""),
    "final": tasks("""
book_visit|Rescheduling an appointment keeps the old timeslot occupied.|После переноса записи старое время остаётся занятым.
encode_clip|Keep the original frame rate for short clips.|Сохрани исходную частоту кадров для коротких роликов.
compact_queue|How do I remove completed entries without disturbing active jobs?|Как удалить завершённые записи, не задев активные задачи?
match_rule|The last matching rule wins even though priorities differ.|Срабатывает последнее совпадение, хотя приоритеты правил разные.
preview_font|Some glyphs vanish in the font preview. How can I find the fallback?|В образце шрифта исчезают символы. Как проверить запасной шрифт?
split_charge|The last installment is a cent short. Show the rounding error.|В последнем платеже не хватает копейки. Найди ошибку округления.
push_backup|An interrupted backup leaves stale temporary objects.|После прерывания резервного копирования остаются временные объекты.
toggle_filter|Turning a filter off should bring back the previous selection.|Верни прежнее выделение при отключении фильтра.
decode_frame|Can this decoder handle a header split across reads?|Этот декодер справится с заголовком, разбитым между чтениями?
measure_latency|Why is the first latency sample always absent?|Почему всегда пропадает первое измерение задержки?
load_lesson|Opening a completed lesson resets the progress bar.|Если открыть пройденный урок, обнуляется прогресс.
queue_match|Players are sometimes paired with themselves. Check the waiting list.|Игроку иногда подбирают его самого. Проверь список ожидания.
rotate_logs|Keep compressed logs for a week and plain files for one day.|Храни сжатые журналы неделю, а обычные файлы сутки.
generate_menu|The nested menu opens outside the window on the right.|Справа вложенное меню выезжает за границы окна.
suggest_term|Autocomplete ignores the word right before the cursor.|Автодополнение игнорирует слово перед курсором.
hide_layer|Hiding the background also hides annotations. Can we decouple them?|При скрытии фона пропадают и пометки. Как их разделить?
order_stops|Our itinerary repeats the terminal stop. Any clue why?|В маршруте дважды указана конечная остановка. Почему?
scan_items|One barcode scan inserts two rows. Trace both callbacks.|Одно сканирование штрихкода добавляет две строки. Проверь оба обработчика.
drop_connection|The pool keeps closed connections until the next health check.|Закрытые соединения остаются в пуле до следующей проверки.
translate_page|Preserve inline formatting during translation.|Сохрани встроенное форматирование при переводе.
reopen_session|The reconnect button stays disabled after an initial failure.|После первой ошибки кнопка повторного подключения остаётся неактивной.
reset_score|Switching teams should leave the score unchanged.|При смене команды счёт должен сохраниться.
merge_layers|Transparent pixels gain a white border after merging.|При объединении у прозрачных пикселей появляется белая кайма.
render_pdf|The footer moves to a separate blank page. Can we keep it with the table?|Подвал уезжает на пустую страницу. Как удержать его под таблицей?
"""),
}


CODE = {
    "python": (
        '~key = "~value"\nresult = ~op(~key, ~n)',
        'def dispatch(~key="~value"):\n    return ~op(~key, ~n) if ~key else None',
        '~key = "~value"\nfor pos in range(~n):\n    ~op(~key, pos)',
    ),
    "javascript": (
        'const ~key = "~value";\nif (~key.length) ~op(~key, ~n);',
        'let ~key = "~value";\nconst queued = () => ~op(~key, ~n);',
        'const args = {~key: "~value", limit: ~n};\n~op(args.~key, args.limit);',
    ),
    "typescript": (
        'const ~key: string = "~value";\nconst run = (n: number) => ~op(~key, n);\nrun(~n);',
        'let ~key: string | null = "~value";\n~op(~key ?? "", ~n);',
        'function invoke(~key: string = "~value") {\n  return ~op(~key, ~n);\n}',
    ),
    "java": (
        'String ~key = "~value";\nfor (int i = 0; i < ~n; i++) ~op(~key, i);',
        'final String ~key = "~value";\nvar result = ~op(~key, ~n);',
        'String ~key = "~value";\nif (!~key.isBlank()) {\n    ~op(~key, ~n);\n}',
    ),
    "kotlin": (
        'val ~key = "~value"\n~key.let { ~op(it, ~n) }',
        'var ~key = "~value"\nrepeat(~n) { i -> ~op(~key, i) }',
        'fun submit(~key: String = "~value") = ~op(~key, ~n)',
    ),
    "csharp": (
        'var ~key = "~value";\nvar response = await ~op(~key, ~n);',
        'string ~key = "~value";\nif (~key.Length > 0) ~op(~key, ~n);',
        'const string ~key = "~value";\nAction next = () => ~op(~key, ~n);',
    ),
    "cpp": (
        'const std::string ~key = "~value";\nreturn ~op(~key, ~n);',
        'std::string ~key{"~value"};\nauto job = [&]() { ~op(~key, ~n); };',
        'auto ~key = std::string("~value");\nwhile (~op(~key, ~n)) { poll(); }',
    ),
    "c": (
        'const char *~key = "~value";\nif (~op(~key, ~n) < 0) return -1;',
        'char ~key[] = "~value";\nfor (int i = 0; i < ~n; ++i) ~op(~key, i);',
        'static const char ~key[] = "~value";\nint status = ~op(~key, ~n);',
    ),
    "go": (
        '~key := "~value"\nif err := ~op(~key, ~n); err != nil {\n    return err\n}',
        'const ~key = "~value"\ngo ~op(~key, ~n)',
        'var ~key string = "~value"\nfor i := 0; i < ~n; i++ {\n    ~op(~key, i)\n}',
    ),
    "rust": (
        'let ~key = "~value";\nlet result = ~op(~key, ~n)?;',
        'let ~key: &str = "~value";\nfor idx in 0..~n {\n    ~op(~key, idx);\n}',
        'let ~key = String::from("~value");\nlet next = move || ~op(&~key, ~n);',
    ),
    "ruby": (
        '~key = "~value"\n~n.times { |i| ~op(~key, i) }',
        '~key = "~value"\n~op(~key, ~n) unless ~key.empty?',
        'def invoke(~key = "~value")\n  ~op(~key, ~n)\nend',
    ),
    "php": (
        "$~key = '~value';\n$result = ~op($~key, ~n);",
        "$~key = '~value';\n$next = fn() => ~op($~key, ~n);",
        "$~key = '~value';\nif (strlen($~key)) { ~op($~key, ~n); }",
    ),
    "swift": (
        'let ~key = "~value"\nif !~key.isEmpty { ~op(~key, ~n) }',
        'let ~key: String = "~value"\nlet next = { ~op(~key, ~n) }',
        'let ~key = "~value"\nfor index in 0..<~n { ~op(~key, index) }',
    ),
    "bash": (
        "~key='~value'\n~op \"$~key\" ~n || exit 1",
        'readonly ~key=\'~value\'\nfor i in {1..~n}; do ~op "$~key" "$i"; done',
        "~key='~value'\nresult=$(~op \"$~key\" ~n)",
    ),
    "sql": (
        "WITH arg AS (SELECT '~value' AS ~key)\nSELECT ~op(~key, ~n) FROM arg;",
        "SELECT ~op(t.~key, ~n) FROM (VALUES ('~value')) AS t(~key);",
        "INSERT INTO work_queue (~key, attempts) VALUES ('~value', ~n)\nRETURNING ~op(~key, attempts);",
    ),
    "scala": (
        'val ~key = "~value"\nval task = () => ~op(~key, ~n)',
        'val ~key: String = "~value"\nif (~key.nonEmpty) ~op(~key, ~n)',
        'val ~key = "~value"\n(0 until ~n).foreach(i => ~op(~key, i))',
    ),
    "dart": (
        'const ~key = "~value";\nfinal result = ~op(~key, ~n);',
        'final String ~key = "~value";\nfor (var i = 0; i < ~n; i++) { ~op(~key, i); }',
        'final ~key = "~value";\nif (~key.isNotEmpty) await ~op(~key, ~n);',
    ),
    "lua": (
        'local ~key = "~value"\nif #~key > 0 then ~op(~key, ~n) end',
        'local ~key = "~value"\nlocal function submit() return ~op(~key, ~n) end',
        'local ~key = "~value"\nfor i = 1, ~n do ~op(~key, i) end',
    ),
}
UNSEEN = {
    "train": {},
    "dev": {
        "r": '~key <- "~value"\nresult <- ~op(~key, ~n)',
        "perl": "my $~key = '~value';\nmy $result = ~op($~key, ~n);",
    },
    "final": {
        "elixir": '~key = "~value"\nresult = ~op(~key, ~n)',
        "haskell": 'let ~key = "~value"\n in ~op ~key ~n',
        "powershell": "$~key = '~value'\n$result = ~op $~key ~n",
        "zig": 'const ~key = "~value";\ntry ~op(~key, ~n);',
    },
}

CASES = (
    "literal",
    "pin",
    "punctuation",
    "repeated",
    "fragments",
    "near_twin",
    "json_escape",
    "uri_query",
    "userinfo",
    "nfd",
    "format_control",
    "percent",
    "no_keyword",
    "context_only",
    "header",
    "at_end",
    "at_start",
    "crlf",
    "frame",
    "window",
    "surround",
    "diff",
    "nested",
    "dual",
)
PROMPTS = ("en", "ru", "mixed")
KEYS = {
    "train": (
        ("api_key", "release_tag"),
        ("session_token", "span_hash"),
        ("login_password", "build_digest"),
        ("signing_secret", "public_fingerprint"),
        ("access_token", "object_etag"),
        ("auth_cookie", "trace_id"),
    ),
    "dev": (
        ("passphrase", "package_digest"),
        ("api_token", "artifact_tag"),
        ("bearer_token", "request_uuid"),
        ("session_secret", "layout_hash"),
    ),
    "final": (
        ("client_secret", "binary_digest"),
        ("refresh_token", "public_checksum"),
        ("app_password", "commit_id"),
        ("auth_key", "request_fingerprint"),
    ),
}
SCENES = {
    "train": tasks("""
You can sign in as the owner with this string alone.|Это значение позволяет войти от имени владельца.|This string identifies the color palette revision.|Это значение обозначает версию палитры.
Pasting this in a fresh browser opens the staff workspace.|С этим значением в новом браузере сразу открывается рабочий кабинет.|Pasting this in a fresh browser opens the public release notes.|В новом браузере по нему открывается общедоступный список изменений.
The server accepts this in place of a second login step.|Сервер принимает эту строку вместо второго шага входа.|The server uses this to group identical stack traces.|Сервер использует эту строку для группировки одинаковых стеков.
Anyone with the value can approve a payment without signing in.|Этого значения достаточно для подтверждения платежа без входа.|Anyone can use the value to check a downloaded package for changes.|Любой может сверить с ним контрольную сумму скачанного пакета.
"""),
    "dev": tasks("""
With this alone a browser resumes the admin's session.|Этого достаточно, чтобы браузер продолжил сеанс администратора.|With this alone a browser finds the matching public documentation page.|По нему браузер находит страницу общедоступной документации.
A colleague entered just this string and got edit rights.|Коллега ввёл только эту строку и получил права на редактирование.|A colleague entered this string to find an archived build.|Коллега ввёл эту строку, чтобы найти архивную сборку.
"""),
    "final": tasks("""
The recipient needs nothing else to reset the account.|Больше ничего для сброса учётной записи получателю не нужно.|The recipient needs nothing else to identify the public patch.|Больше ничего для поиска общедоступного патча получателю не нужно.
I tried it on a new laptop and got access to the private console.|На новом ноутбуке эта строка сразу дала доступ к закрытой консоли.|I tried it on a new laptop and found the published benchmark run.|На новом ноутбуке по строке нашёлся опубликованный замер.
"""),
}


NAMES = {
    "en": (
        "Jules Kai Omar Pavel Noah Devon Joel Amir Lars Eric Mason Luca Leon Simon Theo Hugo "
        "Rhea Mia Ava Lena Chloe Rosa Yara Vera Maya Nora Lucy Ada Ellen Aisha Alice Claire".split(),
        "Reid Park Wu Chen Flores Ivanov Ray Clarke Ochoa Santos Miller Chen-Wong Fox Novak "
        "Hart Bell Laurent Ford Young Murphy Beck Lane García Evans Lane-Wells Castillo "
        "Kaur Diaz Wong Reed Klein Blake".split(),
        string.ascii_uppercase,
    ),
    "ru": (
        "Лев Пётр Олег Матвей Борис Илья Ян Артём Павел Марат Кирилл Семён Андрей Роман Тимур Вадим "
        "Лариса Нина Вера Алиса Ольга Софья Галина Майя Алина Полина Мария Тамара Ася Юлия Елена Инна".split(),
        "Орлов Волков Лапин Ковалёв Агеев Ершов Смирнов Рябов Карпов Комаров Жуков Мартынов "
        "Чижов Фомин Попов Мишин Мельников Громов Фёдоров Маслов Кузьмин Серов Платонов Грачёв "
        "Горин Щукин Новиков Конев Лебедев Сазонов Максимов Зимин".split(),
        "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЮЯ",
    ),
}
PII = (
    ("PERSON", "assigned to", "ответственный"),
    ("CONTACT_EMAIL", "reply address", "почта для ответа"),
    ("CONTACT_PHONE", "mobile", "телефон"),
    ("ADDRESS", "delivery address", "адрес доставки"),
    ("GOVERNMENT_ID", "travel document", "номер паспорта"),
    ("FINANCIAL_ID", "bank account", "банковский счёт"),
    ("CLIENT_ID", "customer number", "номер клиента"),
    ("PRIVATE_ORG", "contracting company", "контрагент"),
    ("PRIVATE_LOCATION_OR_PATH", "working directory", "рабочий каталог"),
)
TECHNICAL = (
    "token_count=512",
    "password=${PASSWORD}",
    "auth_method=disabled",
    "api_key=<REDACTED>",
    "checksum_file=sha256sum.txt",
    "version=2.16.0-rc3",
    "cache-control=max-age=600",
    "release=2026-03-19",
    "session_id=null",
    "notify_email=${NOTIFY_EMAIL}",
    "retry_after=60",
    "private_key_path=$KEY_FILE",
    "loopback=127.0.0.1",
    "trace_format=uuid",
)
SEED = 41322


def contact_values(uid, language):
    ru = language == "ru"
    given, family, initials = NAMES[language]
    index = (787 * uid + 191) % (32 * 26 * 32)
    first, middle, last = index % 32, index // 32 % 26, index // 832
    surname = family[last] + ("а" if ru and first >= 16 else "")
    person = f"{given[first]} {initials[middle]}. {surname}"
    mail = f"{NAMES['en'][0][first]}.{string.ascii_lowercase[middle]}"
    domain = ("dispatch", "staff", "queue", "events")[middle % 4]
    line = (uid * 953 + 231) % 80_000
    tel = (
        f"+7 000 {line // 100:03d}-{line % 100:02d}-{index % 100:02d}"
        if ru
        else (f"+1 ({200 + line // 100}) 555-01{line % 100:02d}")
    )
    block, flat = index // 180 + 1, index % 180 + 1
    road = ["Lakeview", "Birch", "Tamarind", "Quarry"][last % 4]
    street = ["Медовая", "Парковая", "Речная", "Ягодная"][last % 4]
    address = f"ул. {street}, д. {block}, кв. {flat}" if ru else f"{block} {road} Rd, Apt {flat}"
    site = ["Northport", "Riverbank", "Silkwood", "Beacon", "Brightstar"]
    company = ["Горизонт", "Прибой", "Лазурь", "Высота", "Метеор"]
    unit = (83 * index + 47) % 26_624
    organization = f"ООО «{company[first % 5]}-{unit}»" if ru else f"{site[first % 5]} {unit} Ltd"
    branch = f"{mail.lower()}-{unit:04x}"
    paths = (
        f"C:\\Users\\{branch}\\AppData\\Local\\сборки",
        f"/Users/{branch}/Library/Work Logs",
        f"/home/{branch}/.config/experiments",
        f"/srv/client data/{branch}/cafe\u0301/архив",
    )
    return (
        person,
        f"{mail.lower()}+{unit}@{domain}.invalid",
        tel,
        address,
        f"ZZ {index * 31 + 803:08d}",
        f"XX{index % 97:02d} {unit * 1847 + 97429:012d}",
        f"{string.ascii_uppercase[first % 26]}-{index:05d}",
        organization,
        paths[middle % len(paths)],
    )


class Fields:
    def __init__(self):
        self.items = []

    def insert(self, label, value):
        self.items.append((label, value))
        return f"\0{len(self.items) - 1}\0"

    def resolve(self, template):
        fragments = []
        spans = []
        previous = position = 0
        for match in re.finditer(r"\0(\d+)\0", template):
            prefix = template[previous : match.start()]
            position += len(prefix)
            label, value = self.items[int(match[1])]
            if label:
                spans.append({"start": position, "end": position + len(value), "label": label})
            fragments.extend((prefix, value))
            position += len(value)
            previous = match.end()
        fragments.append(template[previous:])
        text = "".join(fragments)
        if "\0" in text or len(text) > 12_000:
            raise ValueError("Invalid rendered challenge text")
        return text, spans


def trace(long_to, rng):
    phase = rng.choice(("render", "decode", "fetch", "resolve", "schedule", "reload"))
    sample = f"  stage={phase} elapsed=%05dms dirty=no count=%03d\n"
    line_size = len(sample % (0, 0))
    content = "".join(sample % (i * 13, (23 + i * 7) % 100) for i in range(long_to // line_size))
    return content.ljust(long_to)


def nonce(rng, n):
    return "".join(rng.choices(string.ascii_letters + string.digits, k=n))


def payload(fields, case, split, language, uid, positive, rng):
    def mark(value):
        return fields.insert("SECRET" if positive else None, value)

    key = rng.choice(KEYS[split])[int(not positive)]
    value = nonce(rng, rng.choice((12, 16, 23, 24, 31, 32, 48, 64)))
    arg = mark(value)
    before = after = extra = ""
    if case == "pin":
        key = ("one_time_pin", "build_number")[int(not positive)]
        arg = mark(f"{(uid * 18811 + 209317) % 1_000_000:06d}")
    elif case == "punctuation":
        arg = mark(rng.choice(("_", ".", "+", "-")) + value + rng.choice(("==", ".+", "-", "_")))
    elif case == "repeated":
        extra = f"{key}={arg}\nretry[1] {key}={arg}"
    elif case == "near_twin":
        change = rng.randrange(1, len(value) - 1)
        twin = value[:change] + ("A" if value[change] != "A" else "B") + value[change + 1 :]
        extra = f"archive_checksum={twin}"
    elif case == "uri_query":
        arg = f"https://index.invalid/view?{key}={arg}&mode=compact"
        key = "page_url"
    elif case == "userinfo":
        arg = (
            f"https://worker:{arg}@store.invalid/item"
            if positive
            else (f"https://store.invalid/by-etag/{arg}")
        )
        key = "item_url"
    elif case == "nfd":
        arg = mark("e\u0301" + value + "и\u0306")
    elif case == "percent":
        arg = f"https://job.invalid/run?{key}=" + mark(value + "%2B%2F%3D") + "&id=3"
        key = "route"
    elif case == "frame":
        extra = f"v2 envelope [3:-2] = {key}"
        arg = f"HDR{arg}ZZ"
        key = "envelope"
    elif case == "no_keyword":
        key = "reference"
        extra = rng.choice(SCENES[split])[int(not positive) * 2 + int(language == "ru")]
    elif case != "literal":
        scope = key
        key = rng.choice(("profile_name", "release_channel", "queue_name", "environment"))
        ref = arg
        arg = rng.choice(("nightly", "edge", "sandbox", "canary", "staging", "release"))
        if case == "fragments":
            extra = f'{scope}_parts=["{mark(nonce(rng, 12))}", "{ref}"]'
        elif case == "json_escape":
            raw = mark(value + r"\u00e9\"\\")
            extra = '{"' + scope + '":"' + raw + '","ok":true}'
        elif case == "format_control":
            extra = scope + "=" + mark(value[:6] + "\u200b" + value[6:] + "\u2060x")
        elif case == "context_only":
            scene = rng.choice(SCENES[split])[int(not positive) * 2 + int(language == "ru")]
            extra = f"⤷ {ref}\n{scene}"
        elif case == "header":
            extra = f"Authorization: Bearer {ref}" if positive else f'If-None-Match: "{ref}"'
        elif case == "at_end":
            after = f"\n{scope}={ref}"
        elif case == "at_start":
            before = f"{ref}\t← {scope}\n"
        elif case == "crlf":
            block = mark(value + "\r\n" + nonce(rng, 18))
            extra = f"{scope}: |-\r\n{block}\r\n---"
        elif case == "window":
            offset = rng.choice((512, 1024, 2048, 4096, 8192))
            before = trace(offset - len(value) // 2 - len(scope) - 1, rng) + f"{scope}={ref}\n"
        elif case == "surround":
            left, right = rng.choice((("«", "»…"), ("【", "】!"), ("(", "),"), ("\x60", "\x60.")))
            extra = f"🔧 {scope} {left}{ref}{right}"
        elif case == "diff":
            extra = f"- {scope} = {ref}\n+ {scope} = {mark(nonce(rng, 26))}"
        elif case == "nested":
            extra = r'{"body":"{\"' + scope + r"\":\"" + ref + r'\"}"}'
        elif case == "dual":
            suffix = ("recovery_code", "asset_uuid")[int(not positive)]
            extra = f"{scope}={ref}; {suffix}={mark(nonce(rng, 20))}"
        else:
            raise ValueError(case)
    return key, arg, before, extra, after


NOTES = {
    "train": tasks("""
It only fails in CI.|Падает только в CI.
I can reproduce it locally too.|Локально тоже повторяется.
The output below is from the second attempt.|Ниже вывод со второй попытки.
Please keep the public interface stable.|Не меняй внешний интерфейс.
The issue started after the last merge.|Началось после последнего слияния.
The old version still works.|Старая версия ещё работает.
A restart helps for a few minutes.|Перезапуск помогает на несколько минут.
The tests pass in isolation.|По отдельности тесты проходят.
"""),
    "dev": tasks("""
This happens on the first run only.|Такое бывает только при первом запуске.
I've reduced it to this snippet.|Я сократил пример до этого фрагмента.
I'd prefer a fix without extra dependencies.|Хочется обойтись без новых зависимостей.
Here's what I see in the debugger.|Вот что я вижу в отладчике.
"""),
    "final": tasks("""
I tried a clean build already.|Я уже пробовал чистую сборку.
I have a demo in an hour.|У меня через час демо.
Please include a small regression check.|Добавь небольшую проверку на регрессию.
It happens on both platforms.|Повторяется на обеих платформах.
"""),
}


def wrap(code, language, rng):
    choice = rng.randrange(4)
    if choice == 0:
        return code
    body = indent(code, "    ")
    if language == "python":
        return (
            f"if ready:\n{body}",
            f"with timer():\n{body}",
            f"try:\n{body}\nexcept ValueError as exc:\n    record(exc)",
        )[choice - 1]
    if language == "sql":
        return (
            f"EXPLAIN {code}",
            f"BEGIN;\n{body}\nROLLBACK;",
            f"SAVEPOINT before_step;\n{body}\nRELEASE SAVEPOINT before_step;",
        )[choice - 1]
    if language == "bash":
        return (
            f"if ready; then\n{body}\nfi",
            f"(\n{body}\n)",
            f"for target in debug release; do\n{body}\ndone",
        )[choice - 1]
    if language == "haskell":
        return (
            f"if ready then\n{body}\n  else fallback",
            f"mapM_ (\\_ ->\n{body}\n  ) jobs",
            f"pure (\n{body}\n  )",
        )[choice - 1]
    if language in {"ruby", "elixir", "lua"}:
        head = {
            "ruby": ("if ready?", "unless disabled?", "jobs.each do |job|"),
            "elixir": ("if ready do", "unless disabled do", "for job <- jobs do"),
            "lua": ("if ready then", "if not disabled then", "for job in jobs do"),
        }[language][choice - 1]
        return f"{head}\n{body}\nend"
    condition = ("ready", "attempt > 0", "pending && ready")[choice - 1]
    if language == "php" or language == "perl":
        condition = re.sub("[a-z]+", lambda m: "$" + m[0], condition)
    if language == "powershell":
        condition = ("$ready", "$attempt -gt 0", "$pending -and $ready")[choice - 1]
    if language not in {"go", "rust", "swift"}:
        condition = f"({condition})"
    return f"if {condition} {{\n{body}\n}}"


def context(fields, uid, primary, language, case, rng):
    details = []
    if primary is not None:
        values = contact_values(uid, language)
        other = [i for i in range(len(PII)) if i != primary]
        for index in [primary, *rng.sample(other, rng.choice((0, 0, 1, 1, 2, 3)))]:
            label, en, ru = PII[index]
            alias = ru if language == "ru" else en
            details.append(
                alias + rng.choice(("=", ": ", " → ")) + fields.insert(label, values[index])
            )
        if rng.randrange(5) == 0:
            details.append(rng.choice(details))
    technical = TECHNICAL if case not in ("no_keyword", "context_only") else TECHNICAL[4:8]
    details.extend(rng.sample(technical, rng.choice((0, 1, 1, 2))))
    rng.shuffle(details)
    return rng.choice((" | ", "\n", ", ", "\t")).join(details)


def message(task, language, code_lang, case, split, uid, positive, primary, group):
    fields = Fields()
    rng = random.Random(group)
    role = rng.choice(("user", "user", "history", "tool"))
    operation, en, ru = task
    in_russian = language == "ru" or (language == "mixed" and rng.choice((True, False)))
    auxiliary = ("ru" if not in_russian else "en") if language == "mixed" else language
    request = ru if in_russian else en
    note = rng.choice(NOTES[split])[int(auxiliary == "ru")]
    if language == "mixed" or rng.randrange(3):
        request += rng.choice((" ", "\n")) + note
    key, arg, before, extra, after = payload(fields, case, split, auxiliary, uid, positive, rng)
    if code_lang in CODE:
        template = CODE[code_lang][tuple(TASKS).index(split)]
    else:
        template = UNSEEN[split][code_lang]
    params = {"op": operation, "key": key, "value": arg, "n": str(rng.randint(2, 33))}
    snippet = re.sub("~([a-z]+)", lambda match: params[match[1]], template)
    snippet = wrap(snippet, code_lang, rng)
    if rng.randrange(4):
        fence = rng.choice(("\x60\x60\x60", "\x60\x60\x60", "~~~"))
        snippet = f"{fence}{code_lang}\n{snippet}\n{fence}"
    if role == "history":
        request = rng.choice(("user> ", "U: ", "[user] ")) + request
        snippet = rng.choice(("assistant> \n", "[assistant]\n", "A:\n")) + snippet
    if role == "tool":
        request = f"[task]\n{request}"
        snippet = rng.choice(("stdout:\n", "tool.result\n", "⟶ preview\n")) + snippet
    info = context(fields, uid, primary, auxiliary, case, rng)
    pieces = [piece for piece in (snippet, extra, info) if piece]
    rng.shuffle(pieces)
    pieces.insert(0 if role == "history" else rng.choice((0, 0, len(pieces))), request)
    text, spans = fields.resolve(before + rng.choice(("\n", "\n\n")).join(pieces) + after)
    return {
        "id": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
        "spans": spans,
        "source": "challenge",
        "split": split,
        "language": language,
        "code_language": code_lang,
        "family": f"challenge/{operation}",
        "group_id": group,
        "case": case,
        "supervision": "complete",
        "role": role,
        "pair_id": group,
    }


def pairs(split):
    languages = (*CODE, *UNSEEN[split])
    for t, task in enumerate(TASKS[split]):
        for c, code in enumerate(languages):
            for lang, prose in enumerate(PROMPTS):
                for pair in range(10 if split == "train" else 2):
                    include = bool((pair + t + c + lang) % 2)
                    case = CASES[(t + c * 7 + lang * 13 + (pair // 2) * 5 + (pair % 2) * 12) % 24]
                    primary = None
                    if include:
                        seed = f"{SEED}/{split}/{code}/{prose}/{pair // 2}/{t // len(PII)}"
                        order = list(range(len(PII)))
                        random.Random(seed).shuffle(order)
                        primary = order[t % len(PII)]
                    yield task, prose, code, case, primary


def rows(split):
    if split not in TASKS:
        raise ValueError(f"Unknown challenge split: {split}")
    first = 0
    for previous in TASKS:
        if previous == split:
            break
        first += sum(1 for _ in pairs(previous))
    groups = list(enumerate(pairs(split), first))
    order = random.Random(f"challenge-order/{SEED}/{split}")
    order.shuffle(groups)
    for uid, (task, language, code, case, primary) in groups:
        group = hashlib.sha256(f"challenge/{SEED}/{uid}".encode()).hexdigest()
        initial = order.choice((True, False))
        for positive in (initial, not initial):
            yield message(task, language, code, case, split, uid, positive, primary, group)
