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


def _write_registry(path: Path, rows: list[dict[str, str]]) -> None:
    import json

    path.write_text(json.dumps(rows), encoding="utf-8")


def test_registry_edits_are_picked_up_without_a_restart(tmp_path: Path) -> None:
    import os

    path = tmp_path / "proveedores.json"
    _write_registry(path, [{"rfc": "AAA010101AA1", "razon_social": "A", "estatus": "activo"}])
    repo = JsonProveedorRepository(path)
    registry = ToolRegistry()
    registry.register(make_consultar_proveedor(repo))
    assert (
        registry.invoke("consultar_proveedor", {"rfc": "AAA010101AA1"}).data["estatus"] == "activo"
    )  # type: ignore[index]

    _write_registry(
        path,
        [
            {"rfc": "AAA010101AA1", "razon_social": "A", "estatus": "restringido"},
            {"rfc": "BBB020202BB2", "razon_social": "B", "estatus": "activo"},
        ],
    )
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))  # coarse-mtime safe
    changed = registry.invoke("consultar_proveedor", {"rfc": "AAA010101AA1"}).data
    added = registry.invoke("consultar_proveedor", {"rfc": "BBB020202BB2"}).data
    assert changed is not None and changed["estatus"] == "restringido"
    assert added is not None and added["found"] is True


def test_a_half_saved_registry_keeps_the_last_good_one(tmp_path: Path) -> None:
    import os

    path = tmp_path / "proveedores.json"
    _write_registry(path, [{"rfc": "AAA010101AA1", "razon_social": "A", "estatus": "activo"}])
    repo = JsonProveedorRepository(path)
    path.write_text("[{ not json", encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    found = repo.find("AAA010101AA1")
    assert found is not None and found.estatus == "activo"
    _write_registry(path, [{"rfc": "AAA010101AA1", "razon_social": "A", "estatus": "inactivo"}])
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 9_000_000_000))
    found = repo.find("AAA010101AA1")
    assert found is not None and found.estatus == "inactivo"
