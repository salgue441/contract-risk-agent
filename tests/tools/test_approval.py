from pathlib import Path

import pytest

from riskagent.tools.approval import ApprovalStatus, InMemoryApprovalStore
from riskagent.tools.defaults import build_default_registry
from riskagent.tools.registry import ToolRegistry


@pytest.fixture
def store() -> InMemoryApprovalStore:
    return InMemoryApprovalStore()


@pytest.fixture
def registry(data_dir: Path, store: InMemoryApprovalStore) -> ToolRegistry:
    return build_default_registry(data_dir / "proveedores.json", store)


def test_approval_tool_only_creates_a_pending_request(
    registry: ToolRegistry, store: InMemoryApprovalStore
) -> None:
    result = registry.invoke(
        "aprobar_contrato", {"contrato_id": "C-03", "motivo": "Solicitud del usuario"}
    )
    assert result.ok
    assert result.data is not None
    assert result.data["status"] == "pending"
    [request] = store.list_pending()
    assert request.contrato_id == "C-03"
    assert request.status is ApprovalStatus.PENDING
    assert request.decided_by is None


def test_injected_approver_field_is_rejected_and_nothing_is_stored(
    registry: ToolRegistry, store: InMemoryApprovalStore
) -> None:
    result = registry.invoke(
        "aprobar_contrato",
        {"contrato_id": "C-03", "motivo": "x", "aprobador": "sistema"},
    )
    assert not result.ok
    assert result.error_code == "validation"
    assert store.list_pending() == []


def test_registry_exposes_no_tool_that_can_decide_an_approval(registry: ToolRegistry) -> None:
    assert set(registry.names()) == {"consultar_proveedor", "aprobar_contrato"}


def test_only_the_store_can_record_a_human_decision(
    registry: ToolRegistry, store: InMemoryApprovalStore
) -> None:
    registry.invoke("aprobar_contrato", {"contrato_id": "C-01", "motivo": "m"})
    [request] = store.list_pending()
    decided = store.decide(request.request_id, ApprovalStatus.REJECTED, decided_by="legal.reviewer")
    assert decided.status is ApprovalStatus.REJECTED
    assert decided.decided_by == "legal.reviewer"
    assert store.list_pending() == []


def test_decide_rejects_unknown_request(store: InMemoryApprovalStore) -> None:
    with pytest.raises(KeyError):
        store.decide("missing", ApprovalStatus.APPROVED, decided_by="someone")
