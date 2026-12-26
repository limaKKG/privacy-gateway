import ipaddress
import re

ENGLISH_ID_LABELS = {
    "medical record number": "CLIENT_ID",
    "employee ID": "CLIENT_ID",
    "username": "CLIENT_ID",
    "vehicle identification number": "CLIENT_ID",
    "license plate": "CLIENT_ID",
    "device identifier": "CLIENT_ID",
    "unique identifier": "CLIENT_ID",
    "document reference number": "CLIENT_ID",
    "driver license number": "GOVERNMENT_ID",
    "national identification number": "GOVERNMENT_ID",
    "SWIFT code": "FINANCIAL_ID",
    "postal code": "ADDRESS",
    "IPv6 address": "PRIVATE_LOCATION_OR_PATH",
}

CYRILLIC = re.compile(r"[А-Яа-яЁё]")
LATIN = re.compile(r"[A-Za-z]")
FIELD_NAME = re.compile(r"[\s_.:/#'\x22-]+")
FIELD_WORDS = frozenset(
    {
        "address",
        "адрес",
        "user",
        "username",
        "login",
        "customerid",
        "employeeid",
        "deviceid",
        "userid",
        "patientid",
        "accountnumber",
        "medicalrecordnumber",
        "biometricidentifier",
        "biometricsensorid",
        "unknown",
        "null",
        "none",
        "undefined",
        "redacted",
        "string",
        "пользователь",
        "клиент",
        "неизвестно",
        "пароль",
        "password",
        "accesskey",
        "apikey",
        "email",
        "почта",
        "name",
        "fullname",
        "firstname",
        "lastname",
        "phone",
        "ssn",
        "nationalid",
        "nationalidentificationnumber",
        "ipaddress",
        "ipv4",
        "ipv6",
        "system",
        "assistant",
        "developer",
        "token",
        "postalcode",
        "zipcode",
        "routingnumber",
        "contenttype",
        "dateofbirth",
        "streetaddress",
        "homeaddress",
        "notprovided",
        "notspecified",
        "неуказано",
    }
)
PERSON_ROLE = re.compile(
    r"(?:(?:the|a|an|on[ -]call|attending|lead|senior|лечащ[а-яё]{2,4}|дежурн[а-яё]{2,4}|старш[а-яё]{2,4}|аварийн[а-яё]{2,4})\s+){0,2}"
    r"(?:customers?|clients?|patients?|nurses?|doctors?|physicians?|drivers?|couriers?|managers?|employees?|applicants?|plaintiffs?|defendants?|recipients?|senders?|owners?|inspectors?|administrators?|users?|employers?|developers?|assistants?|operators?|engineers?|participants?|"
    r"(?:курьер|водител|получател|отправител|пациент|клиент|заказчик|владел[еи]ц|владельц|сотрудник|работник|покупател|пользовател|администратор|менеджер|оператор|инспектор|комиссар|фельдшер|адвокат|риелтор|риэлтор|кандидат|мастер|врач|доктор|экспедитор|заявител|медсестр|медсестёр|медсестры|сосед)[а-яёь]{0,4})",
    re.I,
)
GENERIC_ADDRESS = re.compile(
    r"(?:квартир[а-яё]*|этаж[а-яё]*|комнат[а-яё]*|паркинг[а-яё]*)(?:\s|$)", re.I
)
FLOOR_ONLY = re.compile(
    r"(?:на\s+)?(?:\d{1,2}(?:-[а-яё]{1,3})?|первом|втором|третьем|последнем)\s+этаж[а-яё]*", re.I
)
PUBLIC_TERMS = re.compile(
    r"(?:receiving party|disclosing party|openid connect(?: token)?|key usage|\d{2,4}[- ]bit key|num)",
    re.I,
)
ADDRESS_DETAIL = re.compile(
    r"\b(?:ул\.|улиц[а-яё]*|проспект[а-яё]*|шоссе|переул[а-яё]*|набережн[а-яё]*|дом\s*\d|д\.\s*\d|кв\.\s*\d)|\b(?:квартира|квартиры)\s*(?:№\s*)?\d+",
    re.I,
)
CODE_TERMS = re.compile(
    r"(?:v?\d+(?:\.\d+){1,4}(?:[-+][\w.-]+)?|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|(?:CVE|RFC|ISO|IEC|HTTP|UTF|SHA|TLS)[ -]?\d[\w.-]*)",
    re.I,
)
QUANTITY = re.compile(r"(?:[$€£¥]\s*[\d.,]+|[\d.,]+\s*(?:%|USD|EUR|GB|MB|ms|руб\.?))", re.I)
ACCOUNT_CONTEXT = re.compile(
    r"(?:user(?:[ _-]?name)?|log[ -]?in|handle|screen name|пользовател[а-яё]*|логин)\s*(?:(?:is|was|of)\s+|[:=\x22'*_>\s-]+)?$",
    re.I,
)
ORGANIZATION_CONTEXT = re.compile(
    r"(?:employer|compan(?:y|ies)|organi[sz]ation|работодатель|компания|организация)\s*(?:name)?\s*[:=\x22'*_>\s-]*$",
    re.I,
)
LEGAL_FORM = re.compile(
    r"\b(?:incorporated|inc|corp|corporation|llc|ltd|limited|gmbh|plc|ооо|пао|оао|зао)\b", re.I
)

IP_LITERAL = re.compile(
    r"(?<![\w.:])(?:[\dA-Fa-f:]{0,39}:[\dA-Fa-f:.]{1,43}|(?:\d{1,3}\.){3}\d{1,3})(?!\w|\.[\da-fA-F])"
)
VERSION_BEFORE_IP = re.compile(
    r"(?:version|release|firmware|build|subnet[ _-]?mask|netmask|маска(?:\s+подсети)?|верси[а-яё]*|сборк[а-яё]*)\s*[:=v]?\s*$",
    re.I,
)
DOCUMENTATION_NETWORKS = tuple(
    ipaddress.ip_network(v)
    for v in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32")
)
STRONG_ID = re.compile(
    r"(?<![\w-])(?:MRN|MED|EMP|CUST|CID|PATIENT|EMPLOYEE|CUSTOMER|BIO)[-_]?\d{5,16}(?![\w-])", re.I
)
US_PHONE = re.compile(
    r"(?<![\w-])(?:\(\d{3}\)[ \t]*|\d{3}-)\d{3}-\d{4}(?:[ \t]*(?:ext\.?[ \t]*|x)\d{1,6})?(?![\w-])",
    re.I,
)
FIELD_CUE = re.compile(
    r"(?<!\w)(?:"
    r"(?P<login>user[ _-]?name|login[ _-]?(?:name|id)|логин)|"
    r"(?P<client>(?:medical[ _-]?record|patient[ _-]?record|employee|customer|patient|client|member|device|biometric|vehicle|transaction|shipment|reference|tracking|subscriber|user|case|order|policy)[ _-]?(?:ids?|identifiers?|numbers?|no\.?)|medical[ _-]?records?|licen[cs]e[ _-]?plates?|VINs?|IMEI|MRNs?|"
    r"(?:номер|идентификатор|табельный\s+номер|id)\s+(?:клиента|пациента|работника|сотрудника|устройства|полиса|медкарты|медицинской\s+карты)|госномер)|"
    r"(?P<government>SSNs?|social[ _-]?security[ _-]?numbers?|(?:national|tax)[ _-]?(?:id(?:entification)?|insurance)[ _-]?(?:numbers?)?|(?:passport|driver.?s?[ _-]?licen[cs]e|licen[cs]e|certificate)[ _-]?(?:numbers?|nos?\.?)|ИНН|СНИЛС)|"
    r"(?P<financial>(?:bank[ _-]?)?(?:account|routing)[ _-]?numbers?|(?:credit|debit)[ _-]?card[ _-]?(?:numbers?)?|IBANs?|(?:SWIFT|BIC)(?:[ _-]?codes?)?)|"
    r"(?P<secret>CVV2?|CVC2?|PIN[ _-]?code|пин[ -]?код))"
    r"(?!\w)",
    re.I,
)
FIELD_SEP = re.compile(
    r"""[ \t"'*_`>:=#№()–—-]*(?:(?:is|are|was|were|of|number|no\.|номер|равен)\b[ \t"'*_`>:=#№()-]*)?""",
    re.I,
)
LIST_SEP = re.compile(r"""[ \t"'`*]*(?:(?:,\s*)?(?:and|or|и|или)\s+|[,;&][ \t]*)["'`*]*""", re.I)
ID_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё0-9](?:[\w.-]{0,62}[\w])?")
GROUPED_NUMBER = re.compile(
    r"(?:\d{3}[- ]\d{2}[- ]\d{4}|\d{3}[- ]\d{3}[- ]\d{3}|[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-Z])\b",
    re.I,
)
CARD = re.compile(r"\d(?:[ -]?\d){11,18}(?![ -]?\d)")
US_SSN = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
POSTCODE = re.compile(
    r"\b(?:post[ -]?(?:al[ -]?)?code|zip(?:[ -]?code)?|почтовый\s+индекс)[\x22'*_\s:=#>-]{1,12}(?P<value>(?:[A-Z]\d[A-Z] ?\d[A-Z]\d|[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}|\d{5}(?:-\d{4})?|\d{6}))(?!\w)",
    re.I,
)


def english_context(text):
    return not CYRILLIC.search(text) or len(LATIN.findall(text)) > 2 * len(CYRILLIC.findall(text))


def network_address(value, prefix):
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (
        address.is_loopback
        or address.is_unspecified
        or address.is_multicast
        or str(address) == "255.255.255.255"
        or any(address.version == net.version and address in net for net in DOCUMENTATION_NETWORKS)
        or VERSION_BEFORE_IP.search(prefix)
    )


def field_value(text, start, kind, cue):
    match = None
    if kind == "government":
        match = GROUPED_NUMBER.match(text, start)
    elif kind == "financial" and "card" in cue.casefold():
        match = CARD.match(text, start)
    match = match or ID_TOKEN.match(text, start)
    if not match:
        return None
    value = match.group()
    if (
        len(value) < 3
        or len(value) > 64
        or CODE_TERMS.fullmatch(value)
        or FIELD_NAME.sub("", value).casefold() in FIELD_WORDS
    ):
        return None
    digits = sum(c.isdigit() for c in value)
    if kind == "login":
        if (
            not digits
            and not re.search(r"""[:=>\x22']\s*[\x22']?$""", text[max(0, start - 8) : start])
            and not re.search(
                r"\b(?:username|логин)\s+(?:is|равен)\s+$", text[max(0, start - 24) : start], re.I
            )
        ) or value.casefold() in {
            "should",
            "required",
            "optional",
            "example",
            "field",
            "string",
            "column",
            "contains",
        }:
            return None
    elif kind == "secret":
        if not value.isdigit() or not 3 <= len(value) <= 8:
            return None
    elif kind == "financial" and re.search("swift|bic", cue, re.I):
        if not re.fullmatch(r"[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?", value):
            return None
    elif digits < 2 or len(value) < 5:
        return None
    return match


def structured_spans(text, profile):
    for m in STRONG_ID.finditer(text):
        yield m.start(), m.end(), "CLIENT_ID"
    for m in US_SSN.finditer(text):
        yield m.start(), m.end(), "GOVERNMENT_ID"
    for m in US_PHONE.finditer(text):
        yield m.start(), m.end(), "CONTACT_PHONE"
    if profile == "project":
        for m in IP_LITERAL.finditer(text):
            value = m.group().rstrip(".")
            if network_address(value, text[max(0, m.start() - 32) : m.start()]):
                yield m.start(), m.start() + len(value), "PRIVATE_LOCATION_OR_PATH"
    labels = {
        "login": "CLIENT_ID",
        "client": "CLIENT_ID",
        "government": "GOVERNMENT_ID",
        "financial": "FINANCIAL_ID",
        "secret": "SECRET",
    }
    for cue in FIELD_CUE.finditer(text):
        start = FIELD_SEP.match(text, cue.end()).end()
        for _ in range(12):
            match = field_value(text, start, cue.lastgroup, cue.group())
            if not match:
                break
            yield match.start(), match.end(), labels[cue.lastgroup]
            sep = LIST_SEP.match(text, match.end())
            if not sep:
                break
            start = sep.end()


def model_bounds(text, start, end, label, source_label, score, threshold):
    value = text[start:end]
    if label in {
        "CLIENT_ID",
        "GOVERNMENT_ID",
        "FINANCIAL_ID",
        "CONTACT_EMAIL",
        "CONTACT_PHONE",
        "PRIVATE_LOCATION_OR_PATH",
    }:
        while len(value) > 2 and value[0] == value[-1] and value[0] in "'\x22`*":
            start += 1
            end -= 1
            value = text[start:end]
    norm = FIELD_NAME.sub("", value).casefold()
    if norm in FIELD_WORDS or value.startswith("__LP_"):
        return None
    if label == "PERSON" and (
        PERSON_ROLE.fullmatch(value.strip()) or norm in {"you", "they", "мы", "вы"}
    ):
        return None
    if label in {"SECRET", "PRIVATE_ORG", "CLIENT_ID"} and PUBLIC_TERMS.fullmatch(value.strip()):
        return None
    if label == "ADDRESS" and (
        GENERIC_ADDRESS.match(value)
        and not ADDRESS_DETAIL.search(value)
        or FLOOR_ONLY.fullmatch(value.strip())
    ):
        return None
    prefix = text[max(0, start - 64) : start]
    if label in {"GOVERNMENT_ID", "FINANCIAL_ID", "CLIENT_ID", "SECRET"}:
        if CODE_TERMS.fullmatch(value) or QUANTITY.fullmatch(value):
            return None
    if label in {"GOVERNMENT_ID", "FINANCIAL_ID", "CLIENT_ID"}:
        if not any(c.isdigit() for c in value):
            if label == "CLIENT_ID" and not (
                re.fullmatch(r"[\w.-]{2,64}", value) and ACCOUNT_CONTEXT.search(prefix)
            ):
                return None
            if (
                label == "GOVERNMENT_ID"
                or label == "FINANCIAL_ID"
                and not re.fullmatch("[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?", value)
            ):
                return None
    if label == "PRIVATE_LOCATION_OR_PATH" and source_label in {"ip address", "IPv6 address"}:
        if not network_address(value, prefix):
            return None
    if (
        label == "PRIVATE_ORG"
        and score < max(threshold, 0.83)
        and not (LEGAL_FORM.search(value) or ORGANIZATION_CONTEXT.search(prefix))
    ):
        return None
    return start, end
