import asyncio
import re
import secrets
from dataclasses import dataclass

from .detection import RuleDetector
from .errors import require
from .personal import EN_STREET, EN_UNIT, RU_CORE, RU_STREET

STREET = re.compile(f"(?:{RU_STREET}|{EN_STREET})", re.I)
STREET_AND_HOUSE = re.compile(RU_CORE, re.I)
UNIT = re.compile(f"(?:{EN_UNIT})$", re.I)


@dataclass
class AddressChoice:
    options: dict
    suffix: str

    @classmethod
    def from_message(cls, masker, original, masked, outgoing):
        if not masker.policy.ask_address or not masker.policy.suggests_area(original):
            return None
        options = {}
        for token, binding in masker.vault.bindings.items():
            address = binding.original
            if binding.label != "ADDRESS" or token not in masked or len(address) > 200:
                continue
            if not STREET.fullmatch(address) or RuleDetector().predict(address):
                continue
            if cls.conflicts(address, masker.private_literals):
                continue
            street = STREET_AND_HOUSE.search(address)
            options[token] = street.group() if street else UNIT.sub("", address)
        return cls(options, outgoing[len(masked) :]) if 0 < len(options) <= 5 else None

    @staticmethod
    def conflicts(address, literals):
        return any(
            literal.casefold() in address.casefold() or address.casefold() in literal.casefold()
            for literal in literals
        )

    def reveal(self, masked, token, literals):
        require(
            isinstance(token, str) and token in self.options and token in masked,
            "invalid_address_choice",
            422,
        )
        address = self.options[token]
        require(not self.conflicts(address, literals), "address_policy_changed", 409)
        base = masked.removesuffix(self.suffix) if self.suffix else masked
        return base.replace(token, address)


class AddressRequests:
    def __init__(self):
        self.pending = {}

    async def ask(self, choice, masked, name, provider, timeout):
        if len(self.pending) >= 8 or timeout < 1:
            return None
        handle = secrets.token_urlsafe(24)
        decision = asyncio.get_running_loop().create_future()
        self.pending[handle] = (
            decision,
            {
                "id": handle,
                "name": name,
                "provider": provider,
                "masked": masked,
                "options": choice.options,
                "suffix": choice.suffix,
            },
        )
        try:
            return await asyncio.wait_for(decision, min(30, timeout))
        except TimeoutError:
            return None
        finally:
            self.pending.pop(handle, None)

    def list(self):
        return [record for future, record in self.pending.values() if not future.done()]

    def resolve(self, handle, token):
        item = self.pending.get(handle)
        require(item is not None and not item[0].done(), "address_request_expired", 404)
        future, record = item
        require(
            token is None or isinstance(token, str) and token in record["options"],
            "invalid_address_choice",
            422,
        )
        future.set_result(token)

    def dismiss(self):
        for future, _ in self.pending.values():
            if not future.done():
                future.set_result(None)
