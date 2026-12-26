import argparse
import csv
import gzip
import hashlib
import itertools
import json
import random
import re
import subprocess
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "research/expansion/data.lock.json"
LABELS = set(
    "PERSON CONTACT_PHONE CONTACT_EMAIL CLIENT_ID ADDRESS FINANCIAL_ID GOVERNMENT_ID PRIVATE_LOCATION_OR_PATH PRIVATE_ORG SECRET".split()
)
ALGORITHMS = dict(
    Java=".java",
    Python=".py",
    Rust=".rs",
    Go=".go",
    Ruby=".rb",
    Kotlin=".kt",
    Scala=".scala",
    TypeScript=".ts",
)
CODE = dict(
    py="python",
    js="javascript",
    ts="typescript",
    kt="kotlin",
    rs="rust",
    rb="ruby",
    cs="csharp",
    cc="cpp",
    yml="yaml",
    sh="shell",
)
RUSSIAN = {
    **dict.fromkeys("FIRST_NAME LAST_NAME MIDDLE_NAME FULL_NAME CARDHOLDER_NAME".split(), "PERSON"),
    **dict.fromkeys(
        "INN PASSPORT SNILS OMS DRIVER_LICENSE MILITARY_ID BIRTH_CERTIFICATE".split(),
        "GOVERNMENT_ID",
    ),
    "CREDIT_CARD": "FINANCIAL_ID",
    "CARD_NUMBER": "FINANCIAL_ID",
    "PIN": "SECRET",
    "CVV": "SECRET",
    "PHONE": "CONTACT_PHONE",
    "EMAIL": "CONTACT_EMAIL",
    "IP_ADDRESS": "PRIVATE_LOCATION_OR_PATH",
    "ADDRESS": "ADDRESS",
    "STREET": "ADDRESS",
    "HOUSE": "ADDRESS",
    "APARTMENT": "ADDRESS",
}
MOZILLA = {
    "PERSON": "PERSON",
    "STREET_ADDRESS": "ADDRESS",
    "SECRET_IN_CONTEXT": "SECRET",
    "USERNAME": "CLIENT_ID",
    "ID_IN_CONTEXT": "CLIENT_ID",
}
TRACE = {
    "private_person": "PERSON",
    "private_email": "CONTACT_EMAIL",
    "private_phone": "CONTACT_PHONE",
    "private_address": "ADDRESS",
    "secret": "SECRET",
    "account_number": "CLIENT_ID",
}
LEGACY = (
    [f"data/prepared/{s}.jsonl.gz" for s in ("train", "dev", "calibration", "public_eval")]
    + [
        f"data/{v}/canonical/{s}.jsonl.gz"
        for v in ("research-v1", "research-v2/policy", "research-v2/extraction")
        for s in ("train", "dev")
    ]
    + [
        "runs/codex-study/data/train.jsonl",
        "runs/codex-study/data/dev.jsonl",
        "runs/confirm/gold.jsonl",
    ]
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        for record in f:
            yield json.loads(record)


def verify_files(root, lock, fetch=False):
    for name, spec in lock.items():
        repo, rev = spec["repo"], spec["revision"]
        for rel, expected in spec["files"].items():
            path = root / name / rel
            if not path.exists() and fetch:
                path.parent.mkdir(parents=True, exist_ok=True)
                url = (
                    f"https://codeload.github.com/{repo}/zip/{rev}"
                    if spec.get("platform") == "github"
                    else f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{rel}"
                )
                with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                    subprocess.run(
                        [
                            "curl",
                            "-fsSL",
                            "--proto",
                            "=https",
                            "--proto-redir",
                            "=https",
                            "--retry",
                            "3",
                            "--max-time",
                            "180",
                            "--max-filesize",
                            str(expected["bytes"]),
                            "-o",
                            tmp.name,
                            url,
                        ],
                        check=True,
                    )
                    if sha(Path(tmp.name)) != expected["sha256"]:
                        raise ValueError(f"source digest mismatch: {path}")
                    path.hardlink_to(tmp.name)
            if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
                raise ValueError(f"source lock mismatch: {path}")


def parquet(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        yield from batch.to_pylist()


def span(a, b, label):
    return dict(start=a, end=b, label=label)


def document(
    source,
    split,
    language,
    family,
    origin,
    text,
    spans,
    case,
    code="none",
    full=False,
    role="user",
    **meta,
):
    return dict(
        id=key(text),
        source=source,
        split=split,
        language=language,
        code_language=code,
        family=source + "/" + key(str(family))[:24],
        group_id=source + "/" + key(str(origin))[:24],
        origin=str(origin),
        text=text,
        spans=spans,
        case=case,
        role=role,
        supervision="complete" if full else "positive_only",
        **meta,
    )


def project(raw, labels, stats):
    result = []
    for s in sorted(raw, key=lambda x: (x["start"], -x["end"])):
        if s["type"] not in labels:
            stats["unmapped_span_" + s["type"]] += 1
        elif result and s["start"] < result[-1]["end"]:
            stats["nested_or_overlapping_spans_omitted"] += 1
        else:
            result.append(span(s["start"], s["end"], labels[s["type"]]))
    return result


def decode_bio(row):
    tokens, tags, text = json.loads(row["tokens"]), json.loads(row["ner_tags"]), row["text"]
    if len(tokens) != len(tags):
        raise ValueError("BIO length")
    end, active, spans = 0, None, []
    for token, tag in zip(tokens, tags, strict=True):
        while end < len(text) and text[end].isspace():
            end += 1
        if not token or not text.startswith(token, end):
            raise ValueError("nonliteral token")
        start, end = end, end + len(token)
        if tag == "O":
            active = None
        elif tag.startswith("B-"):
            active = tag[2:]
            spans.append(dict(type=active, start=start, end=end))
        elif tag.startswith("I-") and tag[2:] == active:
            spans[-1]["end"] = end
        else:
            raise ValueError("invalid BIO")
    if text[end:].strip():
        raise ValueError("uncovered tail")
    return spans


def russian(raw, split, counts):
    if split in ("train", "dev"):
        stage = "train" if split == "train" else "validation"
        stats = counts["ru"]
        for r in parquet(raw / f"ru/data/{stage}.parquet"):
            stats["read"] += 1
            if r["development_exposed"] != (split == "dev"):
                raise ValueError("unexpected upstream exposure")
            spans = project(r["entities"], RUSSIAN, stats)
            if spans:
                yield document(
                    "ru", split, "ru", r["group_id"], r["id"], r["text"], spans, "synthetic_ru"
                )
            else:
                stats["no_mapped_span"] += 1
    if split in ("train", "final"):
        name, file = ("rulog", "train") if split == "train" else ("rubench", "test")
        stats = counts[name]
        with (raw / name / f"{file}.csv").open(encoding="utf-8-sig", newline="") as stream:
            for i, r in enumerate(csv.DictReader(stream)):
                stats["read"] += 1
                try:
                    spans = project(decode_bio(r), RUSSIAN, stats)
                except ValueError:
                    stats["unrecoverable_bio"] += 1
                    continue
                if spans:
                    yield document(name, split, "ru", i, i, r["text"], spans, "bio_projection")
                else:
                    stats["no_mapped_span"] += 1


def english(raw, split, counts):
    if split in ("train", "dev", "final"):
        stage = {"train": "train", "dev": "validation", "final": "test"}[split]
        stats = counts["mozilla"]
        cols = ["language", "text", "spans", "group_id", "source", "id"]
        for r in parquet(raw / f"mozilla/data/{stage}.parquet", cols):
            stats["read"] += 1
            if r["language"] != "en" or r["source"] not in (
                "synthetic",
                "adversarial",
                "handwritten",
                "openpii",
            ):
                stats["other_language_or_source"] += 1
                continue
            spans = project([dict(s, type=s["label"]) for s in r["spans"]], MOZILLA, stats)
            if spans:
                yield document(
                    "mozilla", split, "en", r["group_id"], r["id"], r["text"], spans, r["source"]
                )
            else:
                stats["no_mapped_span"] += 1
    if split == "final":
        stats = counts["trace"]
        for r in parquet(raw / "trace/data/train.parquet"):
            stats["read"] += 1
            bases, text, raw_spans = {}, "", []
            for t in r["turns"]:
                for channel in ("user", "assistant"):
                    text += channel + ": "
                    bases[t["turn"], channel] = len(text)
                    text += t[channel] + "\n"
            for s in r["spans"]:
                base = bases[s["turn"], s["source"]]
                a, b = base + s["start"], base + s["end"]
                if text[a:b] != s["text"]:
                    raise ValueError("TRACE annotation mismatch")
                raw_spans.append(dict(start=a, end=b, type=s["label"]))
            spans = project(raw_spans, TRACE, stats)
            if spans:
                yield document(
                    "trace",
                    split,
                    "en",
                    r["id"],
                    r["id"],
                    text,
                    spans,
                    "multi_turn",
                    role="history",
                )
            else:
                stats["no_mapped_span"] += 1


def creddata(raw, counts):
    stats = counts["cred"]
    for r in load(raw / "cred/eval_creddata.jsonl"):
        stats["read"] += 1
        truth = r["ground_truth"]
        if truth == "X" or (
            truth == "T" and r["label"] not in ("api_key", "password", "token", "private_key")
        ):
            stats["ambiguous_or_out_of_scope"] += 1
            continue
        fields = r["spans" if truth == "T" else "hard_negatives"]
        if not fields:
            stats["no_candidate_bounds"] += 1
            continue
        s, text = fields[0], r["text"]
        a, b = s["start"], s["end"]
        if len(fields) != 1 or text[a:b] != s["value"] or not 0 <= a < b <= len(text):
            raise ValueError("CredData annotation mismatch")
        if not s["value"].strip():
            stats["blank_surface"] += 1
            continue
        lang = r["language_ext"].lower()
        yield document(
            "cred",
            "final",
            "und",
            r["cluster_id"],
            r["id"],
            text,
            [span(a, b, "SECRET")] if truth == "T" else [],
            r["label"] or "annotated_decoy",
            CODE.get(lang, lang),
            role="file",
            hard_negatives=[] if truth == "T" else [[a, b]],
        )


def structure(code):
    parts = re.findall(r"[\w]+|[^\s\w]", code.casefold())
    tokens = ["X" if re.match(r"\w", p) else p for p in parts]
    return key(" ".join(tokens))


def probes(source, split, language, family, origin, code, request, snippet):
    digest = key("expansion-42/" + source + "/" + origin)
    seed = int(digest[:16], 16)
    rng = random.Random(seed)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnopqrstuvwxyz23456789"
    z = "".join(rng.choices(alphabet, k=rng.choice([9, 14, 23, 32, 41])))
    if split != "final":
        prefix, control, end = (
            ("временный пароль [", "номер сборки [", "]")
            if language == "ru" and seed % 4 == 0
            else rng.choice(
                [
                    ('password="', 'revision="', '"'),
                    ("session_key: ", "asset_digest: ", ","),
                    ("Access-Token: ", "Trace-Id: ", "\r\n"),
                    ('{"clientToken":"', '{"releaseId":"', '"}'),
                    ("cookie: session=", "label: version=", ";"),
                ]
            )
        )
        value = rng.choice([z, z[:5] + "/" + z[5:] + "=", z + "!#", z[:6] + "_" + z[6:]])
        layout = rng.randrange(3)
    else:
        prefix, control, end = rng.choice(
            [
                ("auth.pass = '", "test.run = '", "'."),
                ("clientSecret => «", "outputChecksum => «", "»"),
                ("?refresh_token=", "?request_id=", "&format=raw"),
                ("Authorization: Bearer ", "Build fingerprint: ", "\n"),
                ('{"login":{"passphrase":"', '{"report":{"traceId":"', '"}}'),
                ("db://user:", "build://release/", "@db.invalid:5432/"),
            ]
        )
        value = rng.choice([z, z[:3] + "." + z[3:] + "==", "x-" + z + "+", z[:4] + "%3A" + z[4:]])
        layout = rng.randrange(3)
    base = chr(96) * 3
    fence = base + code + "\n" + snippet + "\n" + base
    pair = key("pair/" + digest)
    for positive in (False, True):
        head = prefix if positive else control
        context = head + value + end
        parts = [request, fence]
        if positive or seed % 3:
            parts.insert(layout, context)
        text = "\n\n".join(parts)
        spans = []
        if positive:
            if text.count(value) != 1:
                raise ValueError("ambiguous probe")
            pos = text.index(value)
            spans.append(span(pos, pos + len(value), "SECRET"))
        yield document(
            source,
            split,
            language,
            family,
            origin,
            text,
            spans,
            ("before", "between", "after")[layout],
            code,
            True,
            pair_id=pair,
            code_hash=key(norm(snippet)),
            structure_hash=structure(snippet),
            scope="public_exercise_injected_secrets",
        )


def code_tasks(raw, lock, split, counts):
    if split in ("train", "dev"):
        stage = "train" if split == "train" else "validation"
        for r in parquet(raw / f"mbpp/full/{stage}-00000-of-00001.parquet"):
            counts["mbpp"]["read"] += 1
            yield from probes(
                "mbpp", split, "en", r["task_id"], str(r["task_id"]), "python", r["text"], r["code"]
            )
    if split == "train":
        prompts = {
            "ru": [
                "Что будет на пустом входе?",
                "Разбери сложность по памяти.",
                "Хочу упростить код. С чего начать?",
                "Где здесь лучше проверить границы?",
                "Проверь, нет ли лишних копирований.",
                "Объясни этот фрагмент на примере.",
            ],
            "en": [
                "Can you give me a minimal test?",
                "What does this do with empty input?",
                "Walk me through the memory use.",
                "Suggest clearer variable names.",
                "Can I simplify this?",
                "Where could this fail on large inputs?",
            ],
            "mixed": [
                "Нужен code review. Any edge cases?",
                "Help me refactor this, сохрани интерфейс.",
                "Что с time complexity? Show an example.",
                "Проверь обработку empty input.",
                "Напиши unit test for this function.",
                "Не меняй API. Can this be faster?",
            ],
        }
        seen = set()
        for repo, suffix in ALGORITHMS.items():
            stats = counts["algorithms"]
            with zipfile.ZipFile(raw / repo / "source.zip") as z:
                if (
                    "permission is hereby granted"
                    not in z.read(lock[repo]["notice"]).decode().lower()
                ):
                    raise ValueError("notice mismatch")
                for path in sorted(z.namelist()):
                    if not path.endswith(suffix):
                        continue
                    stats["read"] += 1
                    local = path.split("/", 1)[1]
                    if re.search(
                        r"(?i)crypt|cipher|security|password|/rsa|private_key|secret|auth|token|keygen",
                        local,
                    ):
                        stats["excluded_topic"] += 1
                        continue
                    if not 160 <= z.getinfo(path).file_size <= 5000:
                        stats["outside_sample_length"] += 1
                        continue
                    code = z.read(path).decode("utf-8")
                    if re.search(
                        r"(?i)(?:[\w.+-]+@[\w.-]+\.|://[^/\s]+:.*@|password|api[-_]?key|PRIVATE KEY|@author|copyright|authorization:|/users/|/home/|BEGIN CERTIFICATE|[\w+/]{40})",
                        code,
                    ):
                        stats["excluded_attribution_or_pattern"] += 1
                        continue
                    if norm(code) in seen:
                        stats["duplicate_code"] += 1
                        continue
                    seen.add(norm(code))
                    name = repo + "/" + local
                    n = int(key(name)[:10], 16)
                    lang = ("ru", "en", "mixed")[n % 3]
                    request = prompts[lang][(n // 3) % len(prompts[lang])]
                    yield from probes(
                        "algorithms", split, lang, name, name, repo.lower(), request, code
                    )
    if split == "final":
        for src in ("pack", "packru"):
            for path in sorted((raw / src).rglob("*.parquet")):
                for r in parquet(path):
                    counts["humaneval"]["read"] += 1
                    number = r["task_id"].rsplit("/", 1)[1]
                    is_ru = src == "packru"
                    code = "python" if is_ru else CODE.get(path.parent.name, path.parent.name)
                    req = (
                        "Проверь решение и предложи тесты."
                        if is_ru
                        else "Review the implementation and suggest a regression test."
                    )
                    yield from probes(
                        "humaneval",
                        split,
                        "ru" if is_ru else "en",
                        number,
                        src + "/" + r["task_id"],
                        code,
                        req,
                        r["prompt"] + r["canonical_solution"],
                    )


def candidates(raw, lock, split, counts):
    import challenge

    yield from challenge.rows(split)
    yield from code_tasks(raw, lock, split, counts)
    yield from russian(raw, split, counts)
    yield from english(raw, split, counts)
    if split == "final":
        yield from creddata(raw, counts)


def check(row, split):
    text = row["text"]
    if not text.strip() or row["id"] != key(text) or row["split"] != split:
        raise ValueError(f"invalid document {row['id']}")
    if row["source"] == "cred" and split != "final":
        raise ValueError("evaluation-only source")
    if row["supervision"] not in ("complete", "positive_only"):
        raise ValueError("invalid scope")
    if row["supervision"] == "positive_only" and not row["spans"] and not row.get("hard_negatives"):
        raise ValueError("empty partial example")
    end = 0
    for s in row["spans"]:
        a, b = s["start"], s["end"]
        if (
            type(a) is not int
            or type(b) is not int
            or not end <= a < b <= len(text)
            or s["label"] not in LABELS
        ):
            raise ValueError(f"invalid span {row['id']}")
        end = b


def keys(r):
    text = r["text"]
    yield "normalized", key(norm(text))
    yield "group", r["group_id"]
    yield "family", r["family"]
    if r.get("code_hash"):
        yield "code", r["code_hash"]
        yield "structure", r["structure_hash"]
    parts, end = [], 0
    for s in r["spans"]:
        a, b = s["start"], s["end"]
        parts.extend([text[end:a], "◊"])
        surface = norm(text[a:b])
        if s["label"] == "SECRET":
            yield "secret_surface", key(surface)
        if s["label"] not in ("ADDRESS", "PERSON", "PRIVATE_ORG"):
            yield "identifier_surface", key(surface)
        end = b
    parts.append(text[end:])
    shape = re.sub(r"\d+", "0", norm("".join(parts)))
    if len(shape) >= 16:
        yield "masked_template", key(shape)


def legacy_index(root):
    seen, audit = set(), {}
    for rel in LEGACY:
        path = root / rel
        n = 0
        for row in load(path):
            seen.add(key(norm(row["text"])))
            n += 1
        audit[rel] = dict(rows=n, sha256=sha(path))
    return seen, audit


def filtered(rows, prior, history, stats, split):
    seen = set()
    for pair, items in itertools.groupby(rows, lambda r: r.get("pair_id") or object()):
        group = list(items)
        if group[0].get("pair_id") and len(group) != 2:
            raise ValueError(f"expected adjacent pair: {pair}")
        for r in group:
            check(r, split)
        reason = None
        for r in group:
            if len(r["text"]) > 12000:
                reason = "longer_than_12000"
            for k, v in keys(r):
                if k == "normalized" and v in history:
                    reason = "legacy_normalized"
                elif k == "normalized" and v in seen:
                    reason = "within_split_duplicate"
                elif v in prior[k]:
                    reason = "cross_split_" + k
        if reason:
            stats[group[0]["source"]][reason] += len(group)
            continue
        for r in group:
            seen.add(key(norm(r["text"])))
            yield r


def summarize(rows, split, prior, history):
    current = defaultdict(set)
    sources, pairs = {}, {}
    for r in rows:
        check(r, split)
        for k, v in keys(r):
            if k == "normalized" and (v in history or v in current[k]):
                raise ValueError(f"duplicate normalized document {r['id']}")
            if v in prior[k]:
                raise ValueError(f"cross-split {k}: {r['id']}")
            current[k].add(v)
        if r.get("pair_id"):
            pairs.setdefault(r["pair_id"], []).append(
                (r["group_id"], any(s["label"] == "SECRET" for s in r["spans"]))
            )
        data = sources.setdefault(
            r["source"],
            dict(
                counts=Counter(),
                labels=Counter(),
                language=Counter(),
                code_language=Counter(),
                role=Counter(),
                case=Counter(),
                families=set(),
                groups=set(),
            ),
        )
        for k in ("language", "code_language", "role", "case"):
            data[k][r[k]] += 1
        data["families"].add(r["family"])
        data["groups"].add(r["group_id"])
        data["labels"].update(s["label"] for s in r["spans"])
        c = data["counts"]
        c["documents"] += 1
        c["positive"] += int(bool(r["spans"]))
        c["secret_documents"] += int(any(s["label"] == "SECRET" for s in r["spans"]))
        c["clean"] += int(r["supervision"] == "complete" and not r["spans"])
        c["hard_negative_candidates"] += len(r.get("hard_negatives", []))
        c[r["supervision"]] += 1
        c["codepoints"] += len(r["text"])
        c["max_codepoints"] = max(c["max_codepoints"], len(r["text"]))
    for p, members in pairs.items():
        if len(members) != 2 or members[0][0] != members[1][0] or members[0][1] == members[1][1]:
            raise ValueError(f"invalid matched pair {p}")
    for data in sources.values():
        for k in ("families", "groups"):
            data[k] = len(data[k])
    for k in current:
        prior[k].update(current[k])
    return dict(
        sources=sources,
        pairs=len(pairs),
        rows=len(current["normalized"]),
        distinct={k: len(v) for k, v in current.items()},
    )


def mix(rows):
    by_source = defaultdict(list)
    full = []
    for r in rows:
        if r["supervision"] == "complete":
            full.append(r)
        else:
            by_source[r["source"]].append(r)
    for records in by_source.values():
        records.sort(key=lambda r: key("42/" + r["id"]))
    n = min(
        len(by_source["mozilla"]) // 2,
        len(by_source["ru"]),
        len(by_source["rulog"]),
        len(full) // 8,
    )
    if n < 100:
        raise ValueError("insufficient external strata")
    return full + by_source["mozilla"][: 2 * n] + by_source["ru"][:n] + by_source["rulog"][:n]


def order(r):
    return key("order42/" + r["id"])


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for r in sorted(rows, key=order):
            f.write(line(r))


def inputs(path):
    return {p.name: sha(p) for p in path.glob("*.jsonl")}


def prepare(raw, output, legacy):
    lock = json.loads(LOCK.read_text())
    verify_files(raw, lock)
    history, hashes = legacy_index(legacy)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        version=1,
        seed=42,
        lock_sha256=sha(LOCK),
        previous=hashes,
        splits={},
        exclusions_and_intake={},
    )
    prior = defaultdict(set)
    for split in ("final", "dev", "train"):
        stats = defaultdict(Counter)
        rows = list(filtered(candidates(raw, lock, split, stats), prior, history, stats, split))
        name = "pool" if split == "train" else split
        summary = summarize(rows, split, prior, history)
        report["splits"][name] = summary
        report["exclusions_and_intake"][name] = stats
        write_rows(output / f"{name}.jsonl", rows)
        if split == "train":
            selected = mix(rows)
            write_rows(output / "train.jsonl", selected)
            report["splits"]["train"] = summarize(selected, split, defaultdict(set), history)
        else:
            write_rows(
                output / f"{split}.blind.jsonl", [dict(id=r["id"], text=r["text"]) for r in rows]
            )
        print(name, summary["rows"], flush=True)
        del rows
    report["files"] = inputs(output)
    dump(output / "manifest.json", report)
    return report


def audit(output, legacy, reference):
    prior = defaultdict(set)
    history, hashes = legacy_index(legacy)
    report = json.loads((output / "manifest.json").read_text())
    if reference and reference.read_bytes() != (output / "manifest.json").read_bytes():
        raise ValueError("manifest differs from frozen evidence")
    if (
        report["previous"] != hashes
        or report["lock_sha256"] != sha(LOCK)
        or report["files"] != inputs(output)
    ):
        raise ValueError("changed input or output")
    for name in ("final", "dev", "pool", "train"):
        path = output / f"{name}.jsonl"
        rows = list(load(path))
        split = "train" if name == "pool" else name
        stats = summarize(rows, split, prior if name != "train" else defaultdict(set), history)
        if stats != report["splits"][name]:
            raise ValueError(f"aggregate mismatch in {name}")
        challenge = stats["sources"]["challenge"]
        if (
            set(challenge["labels"]) != LABELS
            or set(challenge["language"]) != {"ru", "en", "mixed"}
            or len(challenge["case"]) < 20
        ):
            raise ValueError("incomplete challenge")
        if name in ("dev", "final"):
            for r, b in zip(rows, load(output / f"{name}.blind.jsonl"), strict=True):
                if b != dict(id=r["id"], text=r["text"]):
                    raise ValueError("blind mismatch")
        if name == "pool":
            expected = hashlib.sha256()
            for r in sorted(mix(rows), key=order):
                expected.update(line(r).encode())
            if expected.hexdigest() != report["files"]["train.jsonl"]:
                raise ValueError("training view outside pool")
        del rows
    print(
        json.dumps(
            {
                "verified": report["files"],
                "rows": {k: v["rows"] for k, v in report["splits"].items()},
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "prepare", "audit"])
    parser.add_argument("--raw", type=Path, default=ROOT / "runs/expansion/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/expansion/frozen")
    parser.add_argument("--legacy", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=LOCK.with_name("evidence.json"))
    args = parser.parse_args()
    if args.command == "fetch":
        verify_files(args.raw, json.loads(LOCK.read_text()), True)
    elif args.command == "prepare":
        prepare(args.raw, args.output, args.legacy)
    else:
        audit(args.output, args.legacy, args.reference)


if __name__ == "__main__":
    main()
