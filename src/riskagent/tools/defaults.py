"""Composition root for the default tool set."""

from __future__ import annotations

from pathlib import Path

from riskagent.tools.approval import ApprovalRequestPort, make_aprobar_contrato
from riskagent.tools.proveedor import JsonProveedorRepository, make_consultar_proveedor
from riskagent.tools.registry import ToolRegistry


def build_default_registry(
    proveedores_path: Path, approvals: ApprovalRequestPort, timeout_s: float = 2.0
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        make_consultar_proveedor(JsonProveedorRepository(proveedores_path), timeout_s)
    )
    registry.register(make_aprobar_contrato(approvals, timeout_s))
    return registry
