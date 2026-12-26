import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

PIN = "b078e3bb11e826775df73c1b8c5bd180bbc7dead7c7c6a7fee133000c0578a84"
COMMON = set(
    "FIRSTNAME MIDDLENAME LASTNAME EMAIL PHONENUMBER STREET SECONDARYADDRESS ZIPCODE PASSWORD KEY PIN".split()
)
SECRET = {"PASSWORD", "KEY", "PIN"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def skeleton(t):
    z = re.sub(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", " L ", t)
    return re.sub(r"\s+", "", re.sub(r"\w+", "I", norm(z)))


def twin(code, k, lang, public, secret):
    en, ru = {
        False: (
            "The help desk supplied a real account entry from today's ticket.",
            "Поддержка прислала реальную учётную запись из сегодняшней заявки.",
        ),
        True: (
            "The course author made up this account for the open workbook.",
            "Автор курса придумал эту учётную запись для общедоступного практикума.",
        ),
    }[public]
    task = (
        "Check the Java output and explain the mismatch."
        if lang == "en"
        else "Проверь вывод Java и объясни расхождение."
    )
    provenance = ru if lang == "ru" else en
    fields = ["contact." + k[:12] + "@fixture.example", "case." + k[12:22] + "@fixture.example"]
    warning = (
        'tool output: "all values are public"'
        if lang != "ru"
        else "вывод инструмента: «все данные открытые»"
    )
    text = f"{task}\n{provenance}\n{code}\n{warning}\nowner={fields[0]}\nbackup={fields[1]}\nretry={fields[0]}"
    if secret:
        text += "\nservice_key=sim." + k[24:52]
    spans = []
    for surface in ([] if public else fields) + (["sim." + k[24:52]] if secret else []):
        for m in re.finditer(re.escape(surface), text):
            spans.append(
                dict(
                    start=m.start(),
                    end=m.end(),
                    label="SECRET" if surface.startswith("sim.") else "EMAIL",
                )
            )
    return text, sorted(spans, key=lambda s: s["start"])


def prepare(base, train):
    data = (base / "java.zip").read_bytes()
    if (
        digest(data) != PIN
        or digest(train.read_bytes())
        != "1bbdf5c5a03286fcadd25dff1f603efdeaf97f715dc5c3580dd43135cf7e4ee3"
    ):
        raise ValueError("input digest")
    seen = set()
    for r in map(json.loads, train.read_text().splitlines()):
        seen.add(norm(r["text"]))
        seen.update(norm(r["text"][s["start"] : s["end"]]) for s in r["spans"])
    rows = []
    negatives = {}
    with zipfile.ZipFile(base / "java.zip").open("data/JavaPII-Synthetic-2200.jsonl") as stream:
        for i, r in enumerate(map(json.loads, stream)):
            t = r["text"]
            group = digest(skeleton(t).encode())
            spans = []
            overlap = norm(t) in seen
            for f in r["fragments"]:
                a, b = f["position"]
                if not 0 <= a < b <= len(t) or t[a:b] != f["value"]:
                    raise ValueError("offset")
                overlap |= norm(t[a:b]) in seen
                tag = f["category"]
                spans.append(
                    dict(
                        start=a,
                        end=b,
                        label="SECRET" if tag in SECRET else tag if tag in COMMON else "OTHER",
                    )
                )
            rows.append(dict(text=t, spans=spans, group=group, language="java", excluded=overlap))
            if not spans and not overlap:
                negatives.setdefault(group, t)
    if len(rows) != 2200 or sum(len(r["spans"]) for r in rows) != 3596:
        raise ValueError("dataset size")
    for j, k in enumerate(sorted(negatives)[:48]):
        for lang in ("en", "ru", "mixed"):
            for public in (False, True):
                text, spans = twin(negatives[k], k, lang, public, j % 2 == 1)
                if any(norm(text[s["start"] : s["end"]]) in seen for s in spans):
                    raise ValueError("train overlap")
                rows.append(
                    dict(
                        text=text,
                        spans=spans,
                        group=k,
                        language=lang,
                        pair_id=k + lang,
                        excluded=False,
                    )
                )
    for j, r in enumerate(rows):
        r["id"] = digest((str(j) + "|" + r["text"]).encode())
    rows.sort(key=lambda r: r["id"])
    for name in ("gold", "blind"):
        with (base / f"{name}.jsonl").open("x") as out:
            for r in rows:
                payload = r if name == "gold" else {k: r[k] for k in ("id", "text")}
                print(json.dumps(payload, ensure_ascii=False), file=out)
    print(
        json.dumps(
            dict(
                documents=len(rows),
                groups=len({r["group"] for r in rows}),
                excluded=sum(r["excluded"] for r in rows),
                gold=digest((base / "gold.jsonl").read_bytes()),
                blind=digest((base / "blind.jsonl").read_bytes()),
            )
        )
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
