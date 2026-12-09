from pathlib import Path

import pytest

from riskagent.tools.proveedor import JsonProveedorRepository, make_consultar_proveedor
from riskagent.tools.registry import ToolRegistry


@pytest.fixture
def registry(data_dir: Path) -> ToolRegistry:
    repo = JsonProveedorRepository(data_dir / "proveedores.json")
    registry = ToolRegistry()
    registry.register(make_consultar_proveedor(repo))
    return registry


def test_restricted_vendor_returns_status_and_reason(registry: ToolRegistry) -> None:
    result = registry.invoke("consultar_proveedor", {"rfc": "DAN210101ZZ9"})
    assert result.ok
    assert result.data is not None
    assert result.data["found"] is True
    assert result.data["estatus"] == "restringido"
    assert "auditoría" in result.data["motivo"]


def test_active_vendor_has_no_reason(registry: ToolRegistry) -> None:
    result = registry.invoke("consultar_proveedor", {"rfc": "GKC150820XY3"})
    assert result.data is not None
    assert result.data["estatus"] == "activo"
    assert result.data["motivo"] is None


def test_unknown_rfc_is_not_an_error(registry: ToolRegistry) -> None:
    result = registry.invoke("consultar_proveedor", {"rfc": "ZZZ990101AA1"})
    assert result.ok
    assert result.data is not None
    assert result.data["found"] is False


def test_rfc_is_normalized_to_uppercase(registry: ToolRegistry) -> None:
    result = registry.invoke("consultar_proveedor", {"rfc": " dan210101zz9 "})
    assert result.ok
    assert result.data is not None
    assert result.data["found"] is True


@pytest.mark.parametrize("bad", ["", "123", "NOT-AN-RFC", "DAN210101ZZ9; DROP TABLE"])
def test_malformed_rfc_is_rejected(registry: ToolRegistry, bad: str) -> None:
    result = registry.invoke("consultar_proveedor", {"rfc": bad})
    assert not result.ok
    assert result.error_code == "validation"
