"""consultar_proveedor: look up a supplier's status in the internal registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Protocol

from pydantic import BaseModel, BeforeValidator, ConfigDict, StringConstraints

from riskagent.tools.registry import ToolSpec

RFC_PATTERN = r"^[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}$"


def _normalize_rfc(value: object) -> object:
    return value.strip().upper() if isinstance(value, str) else value


Rfc = Annotated[str, BeforeValidator(_normalize_rfc), StringConstraints(pattern=RFC_PATTERN)]


class Proveedor(BaseModel):
    rfc: str
    razon_social: str
    estatus: str
    motivo: str | None = None


class ProveedorRepository(Protocol):
    def find(self, rfc: str) -> Proveedor | None: ...


class JsonProveedorRepository:
    """Supplier registry backed by a JSON file. The file is re-read whenever its modification
    time or size changes, so editing it needs no restart of a long-running process. If the new
    content cannot be parsed (e.g. a half-saved edit) the last good registry stays in use and the
    next lookup tries again."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stamp: tuple[int, int] | None = None
        self._by_rfc: dict[str, Proveedor] = {}
        self._load()  # the first load must succeed: a missing/corrupt registry is a startup error

    def _load(self) -> None:
        stat = self._path.stat()
        rows = json.loads(self._path.read_text(encoding="utf-8"))
        self._by_rfc = {row["rfc"].strip().upper(): Proveedor.model_validate(row) for row in rows}
        self._stamp = (stat.st_mtime_ns, stat.st_size)

    def _refresh(self) -> None:
        try:
            stat = self._path.stat()
            if (stat.st_mtime_ns, stat.st_size) != self._stamp:
                self._load()
        except (OSError, ValueError, KeyError, AttributeError):
            pass  # keep serving the last good registry

    def find(self, rfc: str) -> Proveedor | None:
        self._refresh()
        return self._by_rfc.get(rfc.strip().upper())


class ConsultarProveedorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rfc: Rfc


class ConsultarProveedorResult(BaseModel):
    found: bool
    rfc: str
    razon_social: str | None = None
    estatus: str | None = None
    motivo: str | None = None


def make_consultar_proveedor(repo: ProveedorRepository, timeout_s: float = 2.0) -> ToolSpec:
    def handler(args: ConsultarProveedorArgs) -> ConsultarProveedorResult:
        proveedor = repo.find(args.rfc)
        if proveedor is None:
            return ConsultarProveedorResult(found=False, rfc=args.rfc)
        return ConsultarProveedorResult(found=True, **proveedor.model_dump())

    return ToolSpec(
        name="consultar_proveedor",
        description="Consulta el estatus de un proveedor en el padrón interno por su RFC.",
        args_model=ConsultarProveedorArgs,
        handler=handler,
        timeout_s=timeout_s,
    )
