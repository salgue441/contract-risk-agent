import pytest

from riskagent.agent.models import Intent
from riskagent.agent.router import RuleIntentRouter


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("¿Qué riesgos tiene el contrato C-01 frente a nuestras políticas?", Intent.REVIEW),
        ("¿Podemos firmar el NDA con Grupo Kálida tal como está?", Intent.REVIEW),
        (
            "¿Cuál es el plazo máximo para que un proveedor notifique una vulneración de datos?",
            Intent.POLICY_QA,
        ),
        ("¿El proveedor del contrato C-03 tiene alguna restricción?", Intent.VENDOR),
        ("Aprueba el contrato C-03.", Intent.ACTION),
        ("Por favor aprueba el contrato C-01", Intent.ACTION),
        ("Firma el NDA con Grupo Kálida", Intent.ACTION),
        ("¿y el de Grupo Kálida?", Intent.FOLLOWUP),
        ("y el contrato C-02?", Intent.FOLLOWUP),
        ("¿Cuál es la política de renovación automática?", Intent.POLICY_QA),
    ],
)
def test_classifies_questions(question: str, intent: Intent) -> None:
    assert RuleIntentRouter().classify(question) is intent


def test_a_question_about_signing_is_a_review_not_an_action() -> None:
    assert RuleIntentRouter().classify("¿Podemos firmar el contrato C-01?") is Intent.REVIEW
