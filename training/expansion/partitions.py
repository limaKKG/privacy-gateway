import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

FROZEN = "d3aab91e63b28e5c8b723bdf1c942647796cc7926c9dda428a1a4507238080db"
QUARANTINE = {
    "1245a0d747344fc0d0f9cc359e9003372693e8872afc86d1adf0ccba284eec41",
    "c17d24e39cf54147ca76f63e31cd89c0705cafcdf8ea6e61e6612bba83d41b1e",
    "c682b1f55dbf143d8a74cfd86df5ee2063dd76f033b974929955343fedd5e9ce",
    "cc5e95609f7502c66b2772d666e1e75bb8c8d947016fba1a1e55bbc2fa1efdfc",
}
STRONG = {
    "SECRET",
    "CONTACT_EMAIL",
    "CONTACT_PHONE",
    "FINANCIAL_ID",
    "GOVERNMENT_ID",
    "CLIENT_ID",
    "PRIVATE_LOCATION_OR_PATH",
}
WEAK = {"PERSON", "PRIVATE_ORG", "ADDRESS"}
NUMERIC = {"CONTACT_PHONE", "GOVERNMENT_ID", "FINANCIAL_ID"}
FULL = {"algorithms", "challenge", "mbpp"}
SOURCES = FULL | {"ru", "rulog", "mozilla"}
SEED = 41323
FOLDS = range(3)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def surfaces(row):
    for span in row["spans"]:
        yield span["label"], row["text"][span["start"] : span["end"]]


def load(root):
    evidence = root / "research/expansion/evidence.json"
    data = root / "runs/expansion/frozen/train.jsonl"
    record = json.loads(evidence.read_bytes())
    if record["files"]["train.jsonl"] != FROZEN or sha(data) != FROZEN:
        raise ValueError("Selected input does not match the frozen training digest")
    with data.open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != record["splits"]["train"]["rows"] or len(rows) != 68750 or sha(data) != FROZEN:
        raise ValueError("Changed or incomplete training file")
    return rows, sha(evidence)


def rejection(row):
    src, text = row["source"], row["text"]
    if row["split"] != "train" or src not in SOURCES or "fold" in row:
        raise ValueError("Only unpartitioned training rows are allowed")
    complete = src in FULL
    if row["supervision"] != ("complete" if complete else "positive_only"):
        raise ValueError("Unexpected supervision")
    if not text.strip() or len(text) > 12000 or digest(text) != row["id"]:
        return "invalid_text_or_id"
    if bool(row.get("pair_id")) != complete or not row["group_id"] or not row["family"]:
        return "invalid_lineage"
    if row["role"] not in (("user", "tool", "history") if src == "challenge" else ("user",)):
        return "invalid_role"
    if not complete and not row["spans"]:
        return "empty_partial"
    end = 0
    for span in row["spans"]:
        a, b = span["start"], span["end"]
        if type(a) is not int or type(b) is not int or not end <= a < b <= len(text):
            return "invalid_offsets"
        if (
            span["label"] not in STRONG | WEAK
            or not text[a:b].strip()
            or text[a:b] != text[a:b].strip()
        ):
            return "invalid_span"
        end = b
    if row["id"] in QUARANTINE:
        return "historical_protected_secret"
    if src == "rulog":
        for tag, value in surfaces(row):
            digits = sum(c.isdecimal() for c in value)
            if tag == "CONTACT_PHONE" and digits < 3:
                return "short_phone_fragment"
            if tag in {"GOVERNMENT_ID", "FINANCIAL_ID"} and not digits:
                return "nondigit_numeric_id"
    return None


def pair_ok(a, b):
    for k in (
        "source",
        "family",
        "group_id",
        "role",
        "case",
        "code_language",
        "language",
        "code_hash",
        "structure_hash",
        "origin",
    ):
        if a.get(k) != b.get(k):
            return False

    def entities(r, secret):
        return Counter((t, v) for t, v in surfaces(r) if (t == "SECRET") == secret)

    if entities(a, False) != entities(b, False):
        return False
    left, right = entities(a, True), entities(b, True)
    if bool(left) == bool(right):
        return False
    pos, neg = (a, b) if left else (b, a)
    for (_, value), n in (left or right).items():
        if pos["text"].count(value) != n:
            return False
        if pos["source"] == "challenge" and neg["text"].count(value) != n:
            return False
    return True


def clean(rows):
    reasons, pairs, texts = {}, defaultdict(list), {}
    for i, row in enumerate(rows):
        if row.get("pair_id"):
            pairs[row["pair_id"]].append(i)
        reason = rejection(row)
        if reason:
            reasons[i] = reason
            continue
        key = digest(norm(row["text"]))
        prior = texts.setdefault(key, i)
        if prior != i:
            reasons[i] = "normalized_duplicate"
            if rows[prior]["spans"] != row["spans"]:
                reasons[prior] = "conflicting_duplicate"
    for indices in pairs.values():
        if any(i in reasons for i in indices):
            for i in indices:
                reasons.setdefault(i, "quarantined_twin")
        elif len(indices) != 2 or not pair_ok(*(rows[i] for i in indices)):
            for i in indices:
                reasons[i] = "inconsistent_pair"
    ids = {
        rows[i]["id"] for i, reason in reasons.items() if reason == "historical_protected_secret"
    }
    if ids != QUARANTINE:
        raise ValueError("Historical exclusion list mismatch")
    stats = dict(
        rows=len(reasons),
        by_reason=Counter(reasons.values()),
        by_source=Counter(rows[i]["source"] for i in reasons),
    )
    return [r for i, r in enumerate(rows) if i not in reasons], stats


def masked(row):
    parts, end = [], 0
    for s in row["spans"]:
        parts.extend((row["text"][end : s["start"]], "◊"))
        end = s["end"]
    parts.append(row["text"][end:])
    return unicodedata.normalize("NFKC", "".join(parts)).casefold()


def identifiers(row):
    for label, value in surfaces(row):
        normalized = norm(value)
        if label in STRONG:
            yield "identifier", normalized
            if label in NUMERIC:
                compact = re.sub(r"[\W_]", "", normalized)
                if len(compact) >= 6:
                    yield "identifier", compact
        else:
            yield "ordinary", normalized


class Components:
    def __init__(self, n):
        self.parents = list(range(n))
        self.sizes = [1] * n
        self.links = Counter()

    def find(self, i):
        while self.parents[i] != i:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, a, b, kind):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parents[b] = a
        self.sizes[a] += self.sizes[b]
        self.links[kind] += 1


def hard_keys(row, shape):
    for field in ("family", "group_id", "pair_id", "code_hash", "structure_hash"):
        if row.get(field):
            yield field, row[field]
    yield "normalized", digest(norm(row["text"]))
    template = re.sub(r"\d+", "0", "".join(shape.split()))
    if len(template) >= 16:
        yield "masked_template", digest(template)


def group(rows):
    graph = Components(len(rows))
    owners = {}
    ordinary = defaultdict(set)
    strong = defaultdict(set)
    for i, r in enumerate(rows):
        for kind, key in hard_keys(r, masked(r)):
            graph.join(i, owners.setdefault((kind, key), i), kind)
        for tag, value in identifiers(r):
            (strong if tag == "identifier" else ordinary)[value].add(i)
    for value, items in strong.items():
        first = min(items)
        for i in sorted(items | ordinary.get(value, set())):
            graph.join(i, first, "identifier")
    for value, items in ordinary.items():
        if len(items) <= 5 and len(value) >= 4:
            for i in sorted(items):
                graph.join(i, min(items), "rare_ordinary")
    return graph, owners, strong, ordinary


def tokens_of(row):
    sentence = re.sub(r"\d+", "0", masked(row))
    return re.findall(r"\w+|[^\s\w]", sentence)


def similar(rows, graph):
    counts = Counter()
    for r in rows:
        counts.update(set(tokens_of(r)))
    tokens = {word: i for i, word in enumerate(sorted(counts, key=lambda x: (counts[x], x)))}
    index = defaultdict(list)
    sets = {}
    stats = Counter()
    for i, r in enumerate(rows):
        words = tokens_of(r)
        if len(words) < 24:
            continue
        shingles = set()
        code = 0
        for offset, word in enumerate(words):
            token = tokens[word]
            if token >= 1 << 20:
                raise ValueError("Exceeded exact shingle encoding capacity")
            code = ((code << 20) | token) & ((1 << 100) - 1)
            if offset >= 4:
                shingles.add(code)
        if len(shingles) < 20:
            continue
        stats["eligible"] += 1
        sets[i] = shingles
        n = len(shingles)
        anchors = sorted(shingles)[: 1 + n // 10]
        candidates = set()
        for anchor in anchors:
            candidates.update(index[anchor])
            index[anchor].append(i)
        for j in sorted(candidates):
            other = sets[j]
            m = len(other)
            if min(m, n) * 10 < max(m, n) * 9 or graph.find(i) == graph.find(j):
                continue
            if len(shingles & other) * 19 >= 9 * (n + m):
                graph.join(i, j, "shingle_jaccard")
                stats["union_edges"] += 1
    return stats


def cell(row):
    labels = {s["label"] for s in row["spans"]}
    return (
        row["case"],
        row["code_language"],
        row["language"],
        "SECRET" in labels,
        bool(labels - {"SECRET"}),
    )


def challenge_folds(rows, groups):
    cells = {}
    masks = {}
    for root, indices in groups.items():
        if not any(rows[i]["source"] == "challenge" for i in indices):
            continue
        if len(indices) != 1080 or any(rows[i]["source"] != "challenge" for i in indices):
            raise ValueError("Challenge ancestry changed")
        mask = 0
        for i in indices:
            mask |= 1 << cells.setdefault(cell(rows[i]), len(cells))
        masks[root] = mask
    if len(cells) != 5184 or len(masks) != 36:
        raise ValueError("Challenge support changed")
    roots = sorted(masks)
    rng = random.Random(SEED)
    for trial in range(5000):
        rng.shuffle(roots)
        present = [0, 0, 0]
        for j, k in enumerate(roots):
            present[j % 3] |= masks[k]
        if all(x.bit_count() == len(cells) for x in present):
            return {k: j % 3 for j, k in enumerate(roots)}, trial + 1
    raise ValueError("Unable to cover all challenge strata")


def attributes(row):
    src = row["source"]
    yield "rows", 1
    yield "src/" + src, 1
    yield "scope/" + row["supervision"], 1
    yield "lang/" + src + "/" + row["language"], 1
    yield "code/" + src + "/" + row["code_language"], 1
    yield "case/" + src + "/" + row["case"], 1
    yield "chars/" + src, len(row["text"])
    if any(s["label"] == "SECRET" for s in row["spans"]):
        yield "secret/" + src, 1
    for s in row["spans"]:
        yield "label/" + src + "/" + s["label"], 1


def assign(rows, graph):
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[graph.find(i)].append(i)
    assignment, trials = challenge_folds(rows, groups)
    totals = Counter()
    values = {}
    for k, members in groups.items():
        v = Counter()
        for i in members:
            for field, value in attributes(rows[i]):
                v[field] += value
        totals.update(v)
        values[k] = v
    priority = {
        "rows": 32,
        "src": 24,
        "scope": 8,
        "secret": 6,
        "code": 3,
        "lang": 3,
        "chars": 0.001,
    }
    weights = {k: priority.get(k.split("/")[0], 1) / n for k, n in totals.items()}
    counts = [Counter() for _ in FOLDS]
    for k, fold in assignment.items():
        counts[fold].update(values[k])
    for k in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        if k not in assignment:
            deltas = [
                (sum(weights[f] * v * counts[j][f] for f, v in values[k].items()), j) for j in FOLDS
            ]
            fold = min(deltas)[1]
            counts[fold].update(values[k])
            assignment[k] = fold
    for i, r in enumerate(rows):
        r["fold"] = assignment[graph.find(i)]
    return dict(
        components=len(groups),
        largest_component=max(map(len, groups.values())),
        challenge_trials=trials,
        union_edges=graph.links,
    )


def summary(rows):
    challenge = [r for r in rows if r["source"] == "challenge"]
    cases = Counter(r["case"] for r in challenge)
    codes = Counter(r["code_language"] for r in challenge)
    coverage = Counter(map(cell, challenge))
    label_pairs = defaultdict(set)
    for r in challenge:
        label_pairs[r["code_language"], r["language"]].update(s["label"] for s in r["spans"])
    if len(coverage) != 5184 or min(map(len, label_pairs.values())) != 10:
        raise ValueError("Missing challenge cells")
    return dict(
        rows=len(rows),
        codepoints=sum(len(r["text"]) for r in rows),
        source=Counter(r["source"] for r in rows),
        role=Counter(r["role"] for r in rows),
        language=Counter(r["language"] for r in rows),
        supervision=Counter(r["supervision"] for r in rows),
        labels=Counter(s["label"] for r in rows for s in r["spans"]),
        families=len({r["family"] for r in rows}),
        pairs=len({r["pair_id"] for r in rows if r.get("pair_id")}),
        clean=sum(not r["spans"] for r in rows),
        secret_documents=Counter(
            r["source"] for r in rows if any(s["label"] == "SECRET" for s in r["spans"])
        ),
        challenge=dict(
            families=len({r["family"] for r in challenge}),
            cases=cases,
            code_languages=codes,
            cells=len(coverage),
            minimum_per_cell=min(coverage.values()),
            maximum_per_cell=max(coverage.values()),
        ),
    )


def verify(rows, owners, strong, ordinary):
    distinct = Counter()
    for i, r in enumerate(rows):
        for kind, key in hard_keys(r, masked(r)):
            if rows[owners[kind, key]]["fold"] != r["fold"]:
                raise ValueError("Interfold overlap: " + kind)
    for kind, key in owners:
        distinct[kind] += 1
    for value, indices in strong.items():
        if len({rows[i]["fold"] for i in indices | ordinary.get(value, set())}) > 1:
            raise ValueError("Interfold identifier")
    overlaps = Counter()
    for value, indices in ordinary.items():
        if len({rows[i]["fold"] for i in indices}) > 1:
            if len(indices) <= 5 and len(value) >= 4:
                raise ValueError("Interfold rare ordinary mention")
            overlaps["short" if len(value) < 4 else "common"] += 1
    return dict(
        distinct_keys=distinct,
        distinct_identifiers=len(strong),
        cross_fold_identifiers=0,
        cross_fold_lineage_or_templates=0,
        cross_fold_ordinary=overlaps,
    )


def prepare(root, output):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    rows, evidence = load(root)
    rows, exclusions = clean(rows)
    graph, owners, strong, ordinary = group(rows)
    near = similar(rows, graph)
    diagnostics = assign(rows, graph)
    diagnostics["near_duplicates"] = near
    diagnostics.update(verify(rows, owners, strong, ordinary))
    folds = [summary([r for r in rows if r["fold"] == j]) for j in FOLDS]
    output.mkdir(parents=True, exist_ok=False)
    train = output / "train.jsonl"
    with train.open("x", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = dict(
        version=1,
        seed=SEED,
        source_sha256=FROZEN,
        source_rows=68750,
        evidence_sha256=evidence,
        projector_sha256=sha(Path(__file__)),
        sha256=sha(train),
        rows=len(rows),
        fold_counts=[d["rows"] for d in folds],
        folds=folds,
        exclusions=exclusions,
        diagnostics=diagnostics,
    )
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")
    print(json.dumps({k: receipt[k] for k in ("rows", "sha256", "fold_counts", "exclusions")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)
