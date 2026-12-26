from pathlib import Path

from .assets import verify_stock_model
from .errors import GatewayError


def bundled_default(resources):
    root = Path(resources) / "models/gliner-pii"
    if not root.exists() and not root.is_symlink():
        raise GatewayError("model_install_required", 503)
    try:
        verify_stock_model(root, bundled=True, metadata_only=True)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise GatewayError("model_integrity_failed", 503) from exc
    return root
