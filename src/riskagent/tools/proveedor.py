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
    def __init__(self, path: Path) -> None:
        rows = json.loads(path.read_text(encoding="utf-8"))
        self._by_rfc = {row["rfc"]: Proveedor.model_validate(row) for row in rows}

    def find(self, rfc: str) -> Proveedor | None:
        return self._by_rfc.get(rfc)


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
