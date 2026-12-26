import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .sources import TRAIN_LABELS

LABELS = tuple(TRAIN_LABELS)
REVISION = "developer-scenarios-v3.1"
GUIDELINE = "local-privacy-guidelines-v3"
POLICY_VERSION = "contextual-privacy-v3"
REGISTRY = Path(__file__).resolve().parents[3] / "research/scenarios-v3.json"
PATTERN = re.compile(r"\{(" + "|".join(LABELS) + r")(?::(nom|gen|dat|ins|prep))?\}")
CASES = ("nom", "gen", "dat", "ins", "prep")
PUBLIC_FILES = (
    "README.md", "LICENSE", "CHANGELOG.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "SECURITY.md",
    "pyproject.toml", "docs/index.md", "docs/installation.md", "examples/hello_world.py",
    "src/example.py", "tests/example_input.json",
)
PUBLIC_LIBRARIES = (
    "NumPy", "pandas", "requests", "pytest", "FastAPI", "Starlette", "PyYAML", "SciPy",
    "Matplotlib", "SymPy", "urllib3", "jsonschema",
)
NARRATIVE = {
    "ru": {
        "speaker": "В общедоступной программе указан докладчик: ",
        "file": ". Имя файла из открытой документации: ",
        "commit": "Коммит общедоступного примера: ",
        "technical": "; Python 3.12; HTTP 200; общедоступная документация библиотеки ",
        "repeat": "\nПовтор исходного фрагмента: «",
        "checked": "\nПроверка café 🧩 завершена. Сохраните переносы строк без изменений.",
        "reference": "\nСсылка на общедоступную документацию: ",
        "library": "; общедоступная библиотека: ",
        "catalog_org": ". В открытом каталоге учебного примера опубликовано название вымышленной организации: ",
        "catalog_path": ". В том же общедоступном примере опубликован демонстрационный путь: ",
        "frame": "кадр",
    },
    "en": {
        "speaker": "Public speaker credit: ",
        "file": ". Public documentation filename: ",
        "commit": "Public example commit: ",
        "technical": "; Python 3.12; HTTP 200; public library documentation: ",
        "repeat": "\nRepeated original fragment: «",
        "checked": "\nThe café 🧩 check is complete. Keep the line breaks unchanged.",
        "reference": "\nPublic documentation reference: ",
        "library": "; public library: ",
        "catalog_org": ". The public tutorial catalog publishes this fictional organization name: ",
        "catalog_path": ". The same public tutorial publishes this demonstration path: ",
        "frame": "frame",
    },
    "mixed": {
        "speaker": "Public speaker credit: ",
        "file": ". Имя файла из public documentation: ",
        "commit": "Public example commit: ",
        "technical": "; Python 3.12; HTTP 200; общедоступная документация библиотеки ",
        "repeat": "\nПовтор исходного фрагмента / repeated fragment: «",
        "checked": "\nСверка café 🧩 завершена. Keep the line breaks unchanged.",
        "reference": "\nPublic documentation reference: ",
        "library": "; общедоступная библиотека: ",
        "catalog_org": ". В открытом tutorial catalog опубликовано название вымышленной организации: ",
        "catalog_path": ". The same public tutorial publishes this demonstration path: ",
        "frame": "frame",
    },
}
MALE_GIVEN = (
    ("Алексей", "Алексея", "Алексею", "Алексеем", "Алексее", "Alexei"),
    ("Дмитрий", "Дмитрия", "Дмитрию", "Дмитрием", "Дмитрии", "Dmitri"),
    ("Иван", "Ивана", "Ивану", "Иваном", "Иване", "Ivan"),
    ("Михаил", "Михаила", "Михаилу", "Михаилом", "Михаиле", "Mikhail"),
    ("Николай", "Николая", "Николаю", "Николаем", "Николае", "Nikolai"),
    ("Павел", "Павла", "Павлу", "Павлом", "Павле", "Pavel"),
    ("Сергей", "Сергея", "Сергею", "Сергеем", "Сергее", "Sergei"),
    ("Андрей", "Андрея", "Андрею", "Андреем", "Андрее", "Andrei"),
)
FEMALE_GIVEN = (
    ("Анна", "Анны", "Анне", "Анной", "Анне", "Anna"),
    ("Елена", "Елены", "Елене", "Еленой", "Елене", "Elena"),
    ("Ирина", "Ирины", "Ирине", "Ириной", "Ирине", "Irina"),
    ("Мария", "Марии", "Марии", "Марией", "Марии", "Maria"),
    ("Наталья", "Натальи", "Наталье", "Натальей", "Наталье", "Natalia"),
    ("Ольга", "Ольги", "Ольге", "Ольгой", "Ольге", "Olga"),
    ("Татьяна", "Татьяны", "Татьяне", "Татьяной", "Татьяне", "Tatiana"),
    ("Юлия", "Юлии", "Юлии", "Юлией", "Юлии", "Yulia"),
)
MALE_SURNAME = (
    ("Соколов", "Соколова", "Соколову", "Соколовым", "Соколове", "Sokolov"),
    ("Орлов", "Орлова", "Орлову", "Орловым", "Орлове", "Orlov"),
    ("Волков", "Волкова", "Волкову", "Волковым", "Волкове", "Volkov"),
    ("Зайцев", "Зайцева", "Зайцеву", "Зайцевым", "Зайцеве", "Zaitsev"),
    ("Морозов", "Морозова", "Морозову", "Морозовым", "Морозове", "Morozov"),
    ("Павлов", "Павлова", "Павлову", "Павловым", "Павлове", "Pavlov"),
    ("Козлов", "Козлова", "Козлову", "Козловым", "Козлове", "Kozlov"),
    ("Лебедев", "Лебедева", "Лебедеву", "Лебедевым", "Лебедеве", "Lebedev"),
    ("Новиков", "Новикова", "Новикову", "Новиковым", "Новикове", "Novikov"),
    ("Макаров", "Макарова", "Макарову", "Макаровым", "Макарове", "Makarov"),
    ("Фролов", "Фролова", "Фролову", "Фроловым", "Фролове", "Frolov"),
    ("Титов", "Титова", "Титову", "Титовым", "Титове", "Titov"),
)
FEMALE_SURNAME = (
    ("Соколова", "Соколовой", "Соколовой", "Соколовой", "Соколовой", "Sokolova"),
    ("Орлова", "Орловой", "Орловой", "Орловой", "Орловой", "Orlova"),
    ("Волкова", "Волковой", "Волковой", "Волковой", "Волковой", "Volkova"),
    ("Зайцева", "Зайцевой", "Зайцевой", "Зайцевой", "Зайцевой", "Zaitseva"),
    ("Морозова", "Морозовой", "Морозовой", "Морозовой", "Морозовой", "Morozova"),
    ("Павлова", "Павловой", "Павловой", "Павловой", "Павловой", "Pavlova"),
    ("Козлова", "Козловой", "Козловой", "Козловой", "Козловой", "Kozlova"),
    ("Лебедева", "Лебедевой", "Лебедевой", "Лебедевой", "Лебедевой", "Lebedeva"),
    ("Новикова", "Новиковой", "Новиковой", "Новиковой", "Новиковой", "Novikova"),
    ("Макарова", "Макаровой", "Макаровой", "Макаровой", "Макаровой", "Makarova"),
    ("Фролова", "Фроловой", "Фроловой", "Фроловой", "Фроловой", "Frolova"),
    ("Титова", "Титовой", "Титовой", "Титовой", "Титовой", "Titova"),
)
MALE_PATRONYMIC = (
    ("Сергеевич", "Сергеевича", "Сергеевичу", "Сергеевичем", "Сергеевиче", "Sergeevich"),
    ("Иванович", "Ивановича", "Ивановичу", "Ивановичем", "Ивановиче", "Ivanovich"),
    ("Петрович", "Петровича", "Петровичу", "Петровичем", "Петровиче", "Petrovich"),
    ("Алексеевич", "Алексеевича", "Алексеевичу", "Алексеевичем", "Алексеевиче", "Alekseevich"),
    ("Андреевич", "Андреевича", "Андреевичу", "Андреевичем", "Андреевиче", "Andreevich"),
    ("Михайлович", "Михайловича", "Михайловичу", "Михайловичем", "Михайловиче", "Mikhailovich"),
    ("Павлович", "Павловича", "Павловичу", "Павловичем", "Павловиче", "Pavlovich"),
    ("Николаевич", "Николаевича", "Николаевичу", "Николаевичем", "Николаевиче", "Nikolaevich"),
)
FEMALE_PATRONYMIC = (
    ("Сергеевна", "Сергеевны", "Сергеевне", "Сергеевной", "Сергеевне", "Sergeevna"),
    ("Ивановна", "Ивановны", "Ивановне", "Ивановной", "Ивановне", "Ivanovna"),
    ("Петровна", "Петровны", "Петровне", "Петровной", "Петровне", "Petrovna"),
    ("Алексеевна", "Алексеевны", "Алексеевне", "Алексеевной", "Алексеевне", "Alekseevna"),
    ("Андреевна", "Андреевны", "Андреевне", "Андреевной", "Андреевне", "Andreevna"),
    ("Михайловна", "Михайловны", "Михайловне", "Михайловной", "Михайловне", "Mikhailovna"),
    ("Павловна", "Павловны", "Павловне", "Павловной", "Павловне", "Pavlovna"),
    ("Николаевна", "Николаевны", "Николаевне", "Николаевной", "Николаевне", "Nikolaevna"),
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_scenarios(path=REGISTRY):
    scenarios = json.loads(Path(path).read_text())["scenario_families"]
    if len(scenarios) < 60 or len({s["id"] for s in scenarios}) != len(scenarios):
        raise ValueError("at_least_60_unique_scenarios_required")
    if Counter(s["split"] for s in scenarios)["dev"] < 20:
        raise ValueError("at_least_20_dev_families_required")
    for row in scenarios:
        if set(row["templates"]) != {"ru", "en", "mixed"} or row["split"] not in {"train", "dev"}:
            raise ValueError("invalid_scenario_contract")
    return scenarios


def persona(family, number, language, style):
    ordinal = family * 10 + number
    index = ordinal // 2
    female = ordinal % 2 == 1
    given = (FEMALE_GIVEN if female else MALE_GIVEN)[index % 8]
    surname = (FEMALE_SURNAME if female else MALE_SURNAME)[index // 8 % 12]
    patronymic = (FEMALE_PATRONYMIC if female else MALE_PATRONYMIC)[index // 96 % 8]
    forms = {}
    for i, case in enumerate(CASES):
        if language == "en" or (style == "transliteration" and case == "nom"):
            forms[case] = " ".join((given[5], patronymic[5], surname[5]))
        elif style == "initials":
            forms[case] = given[0][0] + ". " + patronymic[0][0] + ". " + surname[i]
        else:
            forms[case] = " ".join((given[i], patronymic[i], surname[i]))
    return forms, "female" if female else "male"


def values_for(scenario, number, variant, language, seed):
    index = scenario["scenario_index"]
    token = digest(f"{REVISION}:{seed}:{scenario['id']}:{number}:{variant}")
    digits = str(int(token[:16], 16)).zfill(20)
    style = ("full_paradigm", "initials", "transliteration")[variant % 3]
    person, gender = persona(index, number, language, style)
    adjective = ("Северный", "Ясный", "Медный", "Лесной", "Речной", "Тихий")[index // 10]
    noun = ("Контур", "Вектор", "Ритм", "Маяк", "Кедр", "Берег", "Парус", "Кварц", "Мост", "Исток")[index % 10]
    path = f"/srv/clients/{token[:8]}/закрытые_данные/переписка/café🧩.json"
    if scenario["stress_long_context"]:
        path = f"/srv/clients/{token[:8]}/" + "/".join(
            f"архив_{i}/согласования/вложения" for i in range(10)) + "/café🧩.json"
    values = {
        "PERSON": person,
        "CONTACT_EMAIL": f"{token[:9]}.{number}@example.org",
        "CONTACT_PHONE": f"+7 ({900 + index}) 555-{number:02d}-{variant:02d}",
        "ADDRESS": (f"{index + 11} Birch Lane, Lakehaven, apartment {number + 1}" if language == "en"
                    else f"г. Сосновый Берег, ул. Липовая, д. {index + 11}, кв. {number + 1}"),
        "GOVERNMENT_ID": f"{digits[:2]} {digits[2:4]} {digits[4:10]}",
        "FINANCIAL_ID": digits,
        "CLIENT_ID": f"C-{token[:4].upper()}-{digits[-6:]}",
        "PRIVATE_ORG": 'ООО «' + adjective + " " + noun + '»',
        "PRIVATE_LOCATION_OR_PATH": path,
        "SECRET": "sk-proj-" + token[:40] if number % 2 == 0 else "Forest!" + token[:11] + "7",
    }
    return values, gender, style


class TextBuilder:
    def __init__(self):
        self.parts = []
        self.position = 0
        self.entities = []
        self.required = []
        self.proposals = []
        self.mentions = []

    def literal(self, value):
        self.parts.append(value)
        self.position += len(value)

    def value(self, value, label, action="MASK", is_entity=True, semantic_type=None):
        span = {"start": self.position, "end": self.position + len(value), "label": label,
                "text": value}
        self.literal(value)
        self.proposals.append(span)
        if is_entity:
            self.entities.append(span)
        if action == "MASK":
            self.required.append(span)
        self.mentions.append({**span, "policy_action": action, "is_target_entity": is_entity,
                              "semantic_type": semantic_type or label})

    def template(self, template, values):
        cursor = 0
        for match in PATTERN.finditer(template):
            self.literal(template[cursor:match.start()])
            label, case = match[1], match[2] or "nom"
            value = values[label][case] if label == "PERSON" else values[label]
            self.value(value, label)
            cursor = match.end()
        self.literal(template[cursor:])

    def text(self):
        return "".join(self.parts)


def generate(seed=42, personas=10, registry=REGISTRY):
    if type(personas) is not int or not 1 <= personas <= 10:
        raise ValueError("personas_must_be_between_1_and_10")
    for scenario in load_scenarios(registry):
        family = scenario["id"]
        for number in range(personas):
            for language in ("ru", "en", "mixed"):
                for variant in range(4):
                    control = variant == 3
                    narrative = NARRATIVE[language]
                    reference_index = scenario["scenario_index"] + number
                    public_file = PUBLIC_FILES[reference_index % len(PUBLIC_FILES)]
                    public_library = PUBLIC_LIBRARIES[reference_index % len(PUBLIC_LIBRARIES)]
                    values, gender, style = values_for(scenario, number, 0 if control else variant,
                                                      language, seed)
                    builder = TextBuilder()
                    if control:
                        builder.literal(scenario["clean_context"][language] + "\n")
                        if number % 2:
                            builder.literal(narrative["speaker"])
                            builder.value(values["PERSON"]["nom"], "PERSON", "KEEP")
                            builder.literal(narrative["file"])
                            builder.value(public_file, "PRIVATE_LOCATION_OR_PATH", "KEEP", False,
                                          "PUBLIC_DOCUMENTATION_FILENAME")
                            builder.literal(narrative["catalog_org"])
                            builder.value(values["PRIVATE_ORG"], "PRIVATE_ORG", "KEEP", False,
                                          "PUBLIC_FICTIONAL_ORGANIZATION")
                            builder.literal(narrative["catalog_path"])
                            builder.value(values["PRIVATE_LOCATION_OR_PATH"], "PRIVATE_LOCATION_OR_PATH",
                                          "KEEP", False, "PUBLIC_DEMONSTRATION_PATH")
                            builder.literal(".")
                        else:
                            builder.literal(narrative["commit"])
                            builder.value(digest(f"public:{seed}:{family}:{number}")[:40], "CLIENT_ID",
                                          "KEEP", False, "PUBLIC_COMMIT_HASH")
                            builder.literal(narrative["technical"])
                            builder.value(public_library, "PRIVATE_ORG", "KEEP", False, "PUBLIC_LIBRARY")
                            builder.literal(".")
                    else:
                        if scenario["stress_long_context"] and variant == 2:
                            builder.literal("🧪 café\n" + "".join(
                                f"{narrative['frame']} {n}: worker.dispatch -> queue.consume -> parser.decode\n"
                                for n in range(140)))
                        builder.template(scenario["templates"][language], values)
                        if variant == 1:
                            first = PATTERN.search(scenario["templates"][language])
                            builder.literal(narrative["repeat"])
                            label, case = first[1], first[2] or "nom"
                            value = values[label][case] if label == "PERSON" else values[label]
                            builder.value(value, label)
                            builder.literal("».")
                        elif variant == 2:
                            builder.literal(narrative["checked"])
                        builder.literal(narrative["reference"])
                        builder.value(public_file, "PRIVATE_LOCATION_OR_PATH", "KEEP", False,
                                      "PUBLIC_DOCUMENTATION_FILENAME")
                        builder.literal(narrative["library"])
                        builder.value(public_library, "PRIVATE_ORG", "KEEP", False, "PUBLIC_LIBRARY")
                    text = builder.text()
                    identity = digest(f"persona:{REVISION}:{seed}:{family}:{number}")
                    yield {
                        "id": f"v3:{family}:{number}:{language}:{variant}", "text": text,
                        "spans": builder.entities, "entity_spans": builder.entities,
                        "required_mask_spans": builder.required, "proposed_spans": builder.proposals,
                        "contextual_mentions": builder.mentions, "language": language,
                        "source": "local-developer-synthetic-v3", "source_revision": REVISION,
                        "license": "CC0-1.0", "source_split": "generated", "split": scenario["split"],
                        "group_id": None, "identity_component": None, "identity_group": identity,
                        "scenario_family": family, "translation_group": f"{family}:{number}:{variant}",
                        "policy_pair_group": f"{family}:{number}",
                        "text_hash": digest(re.sub(r"\s+", " ", text).strip().casefold()),
                        "annotation": "construction_time_exact_offsets_not_human_gold",
                        "annotated_labels": list(LABELS), "label_scope": "all_target_labels",
                        "human_reviewed": False, "annotation_guideline_version": GUIDELINE,
                        "policy_version": POLICY_VERSION, "policy_annotation_complete": True,
                        "explicit_class_cue": bool(scenario["explicit_class_cue"]) if not control else False,
                        "control_kind": ("public_entity_keep" if number % 2 else "clean_public_artifact")
                        if control else "private_positive", "gender": gender,
                        "person_surface_style": style, "development_exposed": False,
                        "long_context_stress": scenario["stress_long_context"] and variant == 2,
                        "intentional_public_references": ["Python", public_library, public_file],
                    }


def connect_components(rows):
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    relationship_counts = Counter()
    for index, row in enumerate(rows):
        for key in ("scenario_family", "identity_group", "translation_group", "policy_pair_group"):
            value = (row["source"], key, row.get(key))
            if value[-1] is None:
                continue
            if value in seen:
                left, right = find(index), find(seen[value])
                if left != right:
                    parent[left] = right
                    relationship_counts[key] += 1
            else:
                seen[value] = index
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[find(index)].append(row)
    report = []
    for members in buckets.values():
        splits = {r["split"] for r in members}
        if len(splits) != 1:
            raise ValueError("relationship_component_crosses_frozen_split")
        identifier = digest("component-v3:" + ":".join(sorted(r["id"] for r in members)))
        for row in members:
            row["group_id"] = row["identity_component"] = identifier
        report.append({"component_id": identifier, "split": next(iter(splits)),
                       "rows": len(members), "scenario_families": sorted({r["scenario_family"] for r in members}),
                       "source": members[0]["source"], "languages": dict(Counter(r["language"] for r in members)),
                       "ids_sha256": digest(json.dumps(sorted(r["id"] for r in members)))})
    return sorted(report, key=lambda x: x["component_id"]), dict(relationship_counts)
