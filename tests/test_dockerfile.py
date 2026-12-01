"""El Dockerfile copia módulo a módulo: un fichero nuevo fuera de la lista deja el
contenedor en bucle de reinicio (`ModuleNotFoundError`) y no lo detecta ningún test
de lógica, porque en local el import funciona. Este test cierra ese hueco.
"""
from __future__ import annotations

import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _modulos_copiados() -> set[str]:
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    copiados: set[str] = set()
    for linea in dockerfile.splitlines():
        if not linea.strip().upper().startswith("COPY "):
            continue
        partes = linea.split()[1:]
        if partes and partes[-1].endswith("./"):
            partes = partes[:-1]
        copiados.update(p for p in partes if p.endswith(".py"))
    return copiados


def test_el_dockerfile_copia_todos_los_modulos():
    en_raiz = {p.name for p in RAIZ.glob("*.py")}
    faltan = en_raiz - _modulos_copiados()
    assert not faltan, f"módulos fuera del COPY del Dockerfile: {sorted(faltan)}"


def test_solo_se_copian_los_modulos_que_existen():
    """Y al revés: un COPY de un fichero borrado rompe el build."""
    inventados = {p for p in _modulos_copiados() if not (RAIZ / p).exists()}
    assert not inventados, f"el Dockerfile copia ficheros que no existen: {sorted(inventados)}"


def test_el_contexto_no_se_copia_entero():
    """`COPY . .` metería el .env (claves del LLM) en las capas de la imagen."""
    dockerfile = (RAIZ / "Dockerfile").read_text(encoding="utf-8")
    assert not re.search(r"^COPY\s+\.\s+", dockerfile, re.MULTILINE)
