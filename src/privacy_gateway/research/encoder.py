from .rewards import validate_spans
from .sources import TRAIN_LABELS


def label_maps():
    names = ["O"] + [f"{prefix}-{label}" for label in TRAIN_LABELS for prefix in ("B", "I")]
    return dict(enumerate(names)), {name: index for index, name in enumerate(names)}


def trim_bounds(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def token_windows(text, tokenizer, max_length=512, stride=128):
    if not isinstance(text, str) or not getattr(tokenizer, "is_fast", False):
        raise ValueError("encoder requires original text and a fast offset tokenizer")
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if type(max_length) is not int or type(stride) is not int or not 0 <= stride < capacity:
        raise ValueError("invalid encoder window or stride")
    encoded = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_length,
                        stride=stride, return_overflowing_tokens=True,
                        return_offsets_mapping=True, return_special_tokens_mask=True)
    windows = []
    for index, ids in enumerate(encoded["input_ids"]):
        offsets = [tuple(pair) for pair in encoded["offset_mapping"][index]]
        special = encoded["special_tokens_mask"][index]
        if len(ids) != len(offsets) or len(ids) > max_length:
            raise ValueError("invalid encoder window")
        if any(type(a) is not int or type(b) is not int or not 0 <= a <= b <= len(text)
               for a, b in offsets):
            raise ValueError("encoder offsets outside original Unicode text")
        if encoded["overflow_to_sample_mapping"][index] != 0:
            raise ValueError("encoder overflow mapping changed document")
        windows.append({"input_ids": ids, "attention_mask": encoded["attention_mask"][index],
                        "offset_mapping": offsets, "special_tokens_mask": special,
                        "window_index": index})
    if not windows:
        raise ValueError("encoder tokenizer emitted no windows")
    return windows


def encode_document(row, tokenizer, max_length=512, stride=128):
    text = row["text"]
    spans = validate_spans(text, [{k: span[k] for k in ("start", "end", "label")}
                                  for span in row["spans"]])
    ordered = sorted(spans)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("encoder_overlapping_gold_spans")
    windows = token_windows(text, tokenizer, max_length, stride)
    all_offsets = sorted({pair for window in windows for pair, special in
                          zip(window["offset_mapping"], window["special_tokens_mask"], strict=True)
                          if not special and pair[0] < pair[1]})
    first = {}
    for index, (start, end, _) in enumerate(spans):
        hits = [(a, b) for a, b in all_offsets if a < end and start < b]
        if not hits or trim_bounds(text, min(a for a, _ in hits), max(b for _, b in hits)) != (
            start, end
        ):
            raise ValueError("encoder_unrepresentable_gold_boundary")
        if any(text[a:min(start, b)].strip() or text[max(end, a):b].strip() for a, b in hits):
            raise ValueError("encoder_token_contains_nonentity_characters")
        first[index] = hits[0]
    _, label_to_id = label_maps()
    result = []
    for window in windows:
        labels = []
        for pair, special in zip(window["offset_mapping"], window["special_tokens_mask"], strict=True):
            start, end = pair
            if special or start == end:
                labels.append(-100)
                continue
            matches = [i for i, (a, b, _) in enumerate(spans) if start < b and a < end]
            if len(matches) > 1:
                raise ValueError("encoder_token_intersects_multiple_entities")
            if not matches:
                labels.append(0)
                continue
            index = matches[0]
            prefix = "B" if pair == first[index] else "I"
            labels.append(label_to_id[f"{prefix}-{spans[index][2]}"])
        if not any(label != -100 for label in labels):
            raise ValueError("encoder_window_has_no_supervised_tokens")
        result.append({**window, "labels": labels, "document_id": row["id"],
                       "id": f"{row['id']}:{window['window_index']}",
                       "window_count": len(windows)})
    return result


def decode_bio(text, offsets, labels):
    if len(offsets) != len(labels):
        raise ValueError("encoder label/offset length mismatch")
    names, _ = label_maps()
    result, current = [], None
    for (start, end), value in zip(offsets, labels, strict=True):
        if type(value) is not int or value not in names or not 0 <= start <= end <= len(text):
            raise ValueError("invalid encoder prediction")
        if start == end:
            continue
        name = names[value]
        if name == "O":
            if current is not None:
                result.append(current)
                current = None
            continue
        prefix, label = name.split("-", 1)
        if current is None or prefix == "B" or current["label"] != label:
            if current is not None:
                result.append(current)
            current = {"start": start, "end": end, "label": label}
        else:
            current["end"] = max(current["end"], end)
    if current is not None:
        result.append(current)
    unique = {}
    for span in result:
        start, end = trim_bounds(text, span["start"], span["end"])
        if start < end:
            unique[start, end, span["label"]] = {"start": start, "end": end, "label": span["label"]}
    result = [unique[key] for key in sorted(unique)]
    validate_spans(text, result)
    return result


def predict_document(model, tokenizer, text, *, device, max_length=512, stride=128,
                     precision="fp32"):
    import contextlib

    import torch

    windows = token_windows(text, tokenizer, max_length, stride)
    selected, input_tokens = {}, 0
    for window in windows:
        batch = {key: torch.tensor([window[key]], dtype=torch.long, device=device)
                 for key in ("input_ids", "attention_mask")}
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (
            str(device).startswith("cuda") and precision == "bf16"
        ) else contextlib.nullcontext()
        with torch.inference_mode(), autocast:
            logits = model(**batch).logits[0].float()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite encoder predictions")
        labels = logits.argmax(dim=-1).tolist()
        real = [i for i, (pair, special) in enumerate(zip(
            window["offset_mapping"], window["special_tokens_mask"], strict=True
        )) if not special and pair[0] < pair[1]]
        input_tokens += len(window["input_ids"])
        for position, index in enumerate(real):
            pair = window["offset_mapping"][index]
            priority = (min(position, len(real) - position - 1), -window["window_index"], -index)
            if pair not in selected or priority > selected[pair][0]:
                selected[pair] = (priority, labels[index])
    offsets = sorted(selected)
    return {"spans": decode_bio(text, offsets, [selected[pair][1] for pair in offsets]),
            "parse_error": None, "input_tokens": input_tokens, "windows": len(windows),
            "window_merge": "most_context_then_earliest_window"}
