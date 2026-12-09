"""Turn a vendor lookup into a cited finding under POL-06/6.2."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from riskagent.domain.models import Chunk, Finding


def build_vendor_finding(party: Chunk, vendor: Mapping[str, Any], policy: Chunk) -> Finding | None:
    """A finding only for restricted vendors; active or unknown vendors produce none."""
    if not vendor.get("found") or vendor.get("estatus") != "restringido":
        return None
    rfc = str(vendor["rfc"])
    quote = (
        f"RFC {rfc}" if f"RFC {rfc}" in party.text else (rfc if rfc in party.text else party.text)
    )
    reason = f" ({vendor['motivo']})" if vendor.get("motivo") else ""
    assert policy.severity is not None and policy.version is not None
    return Finding(
        contract_id=party.doc_id,
        clause=party.clause,
        contract_quote=quote,
        policy_id=policy.doc_id,
        policy_version=policy.version,
        policy_numeral=policy.clause,
        policy_quote=policy.text,
        severity=policy.severity,
        recommendation=(
            f"No contratar con {vendor.get('razon_social', rfc)}: proveedor restringido en el "
            f"padrón interno{reason}. Escalar al área Legal."
        ),
    )
