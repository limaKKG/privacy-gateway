import re
from dataclasses import dataclass

from .detection import EMAIL, Span
from .errors import require
from .recognizers import POSTCODE

CATEGORIES = {"address", "height", "weight"}
AMOUNT = r"\d{1,3}(?:[.,]\d{1,2})?"
HEIGHT = rf"(?:{AMOUNT}\s*(?:см|сантиметр\w*|cm|centimet(?:er|re)s?|метр\w*|met(?:er|re)s?|м|m|inches|inch|in)\b|[4-7]\s*['′]\s*\d{{1,2}}\s*(?:[\"″]|in\b)?)"
WEIGHT = rf"{AMOUNT}\s*(?:кг|килограмм\w*|kg|kilograms?|кил[оа]|фунт\w*|lbs?|pounds?)\b"
HEIGHT_HEAD = r"(?:мой\s+рост|моя\s+длина\s+тела|рост(?:ом)?|my\s+height|height|i(?:\s+am|['’]m))"
WEIGHT_HEAD = r"(?:мой\s+вес|моя\s+масса(?:\s+тела)?|масса\s+тела|вес(?:ом)?|вешу|my\s+(?:body\s+)?weight|weight|i\s+weigh)"
SEP = r"\s*(?:(?:составляет|равен|равна|is|of)\s+|[:=–—-]\s*)?"
NAME = r"[А-Яа-яЁёA-Za-z0-9][А-Яа-яЁёA-Za-z0-9.-]*"
HOUSE = r"\d{1,4}[А-Яа-яA-Za-z]?(?:[/–-]\d{1,4})?"
RU_UNIT = rf"[, \t]+кв(?:артира)?\.?[ \t]*(?:№[ \t]*)?{HOUSE}"
EN_UNIT = r",?[ \t]+(?:(?:apt\.?|apartment|suite|unit)[ \t]*#?[ \t]*|#)[\w-]+"
LOCALITY_WORD = r"(?-i:[А-ЯЁ][а-яёА-ЯЁ-]*)"
LOCALITY_NAME = (
    rf"{LOCALITY_WORD}(?:[ \t]+{LOCALITY_WORD}){{0,2}}(?:[ \t]*\([А-ЯЁа-яё. -]{{2,22}}\))?"
)
CITY = (
    rf"(?:(?:\d{{6}}[ ,\t]+)?(?:г\.|город|пос\.|пгт\.?|село|деревня)[ \t]*{LOCALITY_NAME},[ \t]*)"
)
STREET_KIND = r"(?:ул\.?|улиц[аеу]|проспект[еу]?|пр-т|пр\.|переулок|пер\.?|набережн(?:ая|ой)|наб\.|шоссе|ш\.|бульвар[еу]?|бул\.|б-р|алле[яеию]|алл\.|проезд[еу]?|площад[ьи]|пл\.)"
RU_CORE = rf"(?<!\w){STREET_KIND}[ \t]+{NAME}(?:[ \t]+{NAME}){{0,3}}?[, \t]+(?:дом\s*|д\.?\s*)?(?:№\s*)?{HOUSE}\b(?:[, \t]+(?:корп(?:ус)?\.?|стр\.?)\s*{HOUSE})*"
RU_TAIL = rf"(?:{RU_UNIT}|[, \t]+(?:подъезд|этаж|офис|помещение)\s*(?:№\s*)?{HOUSE})"
RU_STREET = rf"(?<!\w)(?:{CITY})?{RU_CORE}(?:{RU_TAIL}){{0,4}}"
EN_KIND = r"(?:street|road|avenue|lane|drive|boulevard|way|alley|circle|court|terrace|trail|place|square|parkway|(?:st|rd|ave|ln|dr|blvd|cir|ct|ter|trl|pl|sq|pkwy)\b\.?)"
EN_STREET = (
    rf"(?<!\w)\d{{1,5}}[ \t]+(?:[A-Za-z][A-Za-z'’-]*[ \t]+){{1,4}}{EN_KIND}(?!\w)(?:{EN_UNIT})?"
)
FIELD_NAMES = {
    "height": {"height", "bodyheight", "heightcm", "heightm", "heightin", "рост", "ростсм"},
    "weight": {
        "weight",
        "bodyweight",
        "weightkg",
        "weightlbs",
        "масса",
        "массатела",
        "вес",
        "вескг",
    },
    "address": {
        "address",
        "homeaddress",
        "streetaddress",
        "postaladdress",
        "адрес",
        "домашнийадрес",
    },
}
RULES = {
    "address": ("ADDRESS", [re.compile(p, re.I) for p in (RU_STREET, EN_STREET)] + [POSTCODE]),
    "height": (
        "BODY_HEIGHT",
        [
            re.compile(rf"\b{HEIGHT_HEAD}{SEP}(?P<value>{HEIGHT})", re.I),
            re.compile(rf"(?<!\w)(?P<value>{HEIGHT})\s+(?:tall|ростом)\b", re.I),
            re.compile(rf"\b(?:мой\s+рост|my\s+height){SEP}(?P<value>{AMOUNT})(?!\w|[.,]\d)", re.I),
            re.compile(
                rf"""["'](?:height[_-]?(?:cm|in|m)|body[_-]?height|рост(?:_см)?)["']\s*:\s*["']?(?P<value>{AMOUNT})(?!\w|[.,]\d)""",
                re.I,
            ),
        ],
    ),
    "weight": (
        "BODY_WEIGHT",
        [
            re.compile(rf"\b{WEIGHT_HEAD}{SEP}(?P<value>{WEIGHT})", re.I),
            re.compile(rf"(?<!\w)(?P<value>{WEIGHT})\s+(?:весу|весом)\b", re.I),
            re.compile(
                rf"\b(?:мой\s+вес|моя\s+масса\s+тела|я\s+вешу|my\s+weight|i\s+weigh){SEP}(?P<value>{AMOUNT})(?!\w|[.,]\d)",
                re.I,
            ),
            re.compile(
                rf"""["'](?:weight[_-]?(?:kg|lbs)|body[_-]?weight|вес(?:_кг)?)["']\s*:\s*["']?(?P<value>{AMOUNT})(?!\w|[.,]\d)""",
                re.I,
            ),
        ],
    ),
}
NEARBY = re.compile(
    r"\b(?:рядом|поблизости|неподал[её]ку|ближайш\w*|near\s+(?:me|my|this)|nearby|nearest|closest)\b",
    re.I,
)
SEARCH = re.compile(
    r"\b(?:где|найди(?:те)?|найти|поищи(?:те)?|подскажи(?:те)?|покажи(?:те)?|скажи(?:те)?|посоветуй(?:те)?|ищу|where|find|recommend|looking\s+for|show\s+me|is\s+there)\b",
    re.I,
)
NO_CONTEXT = re.compile(
    r"(?:\b(?:не\s+(?:ищи|надо|передава\w*|показыва\w*|использ\w*|указыва\w*|раскрыва\w*|сообща\w*|публику\w*)|скр(?:ой|ыть)|замаскиру\w*|анонимиз\w*|цитат\w*|переведи|перескажи|перепиши|резюмируй|спросил[аи]?|пример\w*|translate|redact|anonymi[sz]e|summari[sz]e|rewrite|example|asked|never|do\s+not|don['’]t|hide)\b|[<>{}`«»“”\"])",
    re.I,
)
CREDENTIAL_NAMES = {
    "authorization",
    "proxyauthorization",
    "cookie",
    "setcookie",
    "apikey",
    "xapikey",
    "xauthtoken",
    "xaccesstoken",
    "accesskey",
    "clientsecret",
    "token",
    "password",
    "passwd",
    "secret",
    "пароль",
    "токен",
}
HEADER = re.compile(
    r"""(?ix)(?<![\w-])(?:proxy-authorization|authorization|x-api-key|api-key|x-auth-token|x-access-token|cookie|set-cookie)\b["']?\s*[:=]\s*["']?\s*(?:(?:basic|bearer|token)\s+)?(?P<value>[^\s,"'\x60;{}\\\]\r\n]+)"""
)
COOKIE = re.compile(
    r"""(?im)(?:^|(?<=[\s"']))(?:set-)?cookie["']?\s*:\s*["']?(?P<value>[^\r\n"'\x60{}\\]+)"""
)
SIGNED_HEADER = re.compile(
    r"""(?im)(?<![\w-])(?:proxy-)?authorization\b["']?\s*[:=]\s*["']?\s*(?P<value>(?:digest|signature|hawk|oauth|aws4-hmac-sha256)\b[^\r\n]+)"""
)


def normalized_key(name):
    return re.sub(r"[-_ .]", "", name.casefold())


def is_credential(name):
    key = normalized_key(name)
    return key in CREDENTIAL_NAMES or key.endswith(
        (
            "apikey",
            "password",
            "secret",
            "authtoken",
            "accesstoken",
            "refreshtoken",
            "sessiontoken",
            "idtoken",
        )
    )


@dataclass(frozen=True)
class PersonalPolicy:
    categories: frozenset = frozenset({"address"})
    nearby_area: str = ""
    ask_address: bool = False

    @classmethod
    def parse(cls, data):
        require(
            isinstance(data, dict)
            and {"categories", "nearby_area"}
            <= set(data)
            <= {"categories", "nearby_area", "ask_address"},
            "invalid_personal_policy",
            422,
        )
        kinds, area = data["categories"], data["nearby_area"]
        require(
            isinstance(kinds, list)
            and len(kinds) <= 3
            and all(isinstance(v, str) and v in CATEGORIES for v in kinds),
            "invalid_personal_policy",
            422,
        )
        require(
            isinstance(area, str)
            and len(area) <= 90
            and (
                not area
                or all(c.isalpha() or c in " ,.-" for c in area)
                and any(c.isalpha() for c in area)
            ),
            "invalid_search_area",
            422,
        )
        ask = data.get("ask_address", False)
        require(type(ask) is bool, "invalid_personal_policy", 422)
        return cls(frozenset(kinds), area.strip(), ask)

    def values(self):
        return {
            "categories": sorted(self.categories),
            "nearby_area": self.nearby_area,
            "ask_address": self.ask_address,
        }

    def spans(self, text):
        spans = []
        for pattern in (HEADER, COOKIE, SIGNED_HEADER):
            for match in pattern.finditer(text):
                spans.append(Span(*match.span("value"), "SECRET"))
        for category in self.categories:
            label, patterns = RULES[category]
            for pattern in patterns:
                for match in pattern.finditer(text):
                    spans.append(Span(*match.span("value" if pattern.groups else 0), label))
        return spans

    def field_label(self, name):
        key = normalized_key(name)
        return next((RULES[c][0] for c in self.categories if key in FIELD_NAMES[c]), None)

    def suggests_area(self, text):
        if not isinstance(text, str) or len(text) > 3000:
            return False
        context = EMAIL.sub(" ", text)
        return bool(
            NEARBY.search(context) and SEARCH.search(context) and not NO_CONTEXT.search(context)
        )
