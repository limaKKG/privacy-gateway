class GatewayError(Exception):
    def __init__(self, code: str, status: int = 400):
        self.code = code
        self.status = status
        super().__init__(code)


def require(condition, code="unsupported_payload", status=400):
    if not condition:
        raise GatewayError(code, status)
