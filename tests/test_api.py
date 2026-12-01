"""Tests de la API: validación, errores, auth y ausencia de bloqueo."""

import pytest
from fastapi.testclient import TestClient

import api
import main as engine
import marketdata

BODY = {
    "indices": ["DAX", "STOXX"],
    "expiry_type": "semanal",
    "dax_price": 25000.0,
    "dax_iv": 0.20,
    "stoxx_price": 6000.0,
    "stoxx_iv": 0.20,
    "narrative": False,
    "source": "manual",
}


@pytest.fixture(autouse=True)
def _sin_red(monkeypatch):
    """Ningún test toca Yahoo: se fijan spot e IV manualmente por petición."""
    marketdata.clear_cache()
    monkeypatch.setattr(api, "APP_TOKEN", "")
    yield
    marketdata.clear_cache()


@pytest.fixture
def client():
    return TestClient(api.app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["version"] == api.VERSION
    assert r.json()["status"] == "ok"


def test_analyze_devuelve_candidatos_coherentes(client):
    r = client.post("/api/analyze", json=BODY)
    assert r.status_code == 200, r.text
    payload = r.json()
    assert set(payload["contracts"]) == {"DAX", "STOXX"}
    rows = payload["candidates"]["DAX"]
    assert rows, "debería haber alguna estructura aceptada"
    for row in rows:
        prem = row["premium_pts"]
        width = row["width_pts"]
        if row["direction"] == "credit":
            assert row["max_loss_eur"] == pytest.approx((width - prem) * 5, abs=0.2)
            assert row["max_profit_eur"] == pytest.approx(prem * 5, abs=0.2)
            assert row["roc"] == pytest.approx(prem / (width - prem), abs=1e-3)
        elif width is None:                      # straddle / strangle
            assert row["max_loss_eur"] == pytest.approx(-prem * 5, abs=0.2)
            assert row["max_profit_eur"] is None and row["roc"] is None
        else:                                    # vertical de débito
            assert row["max_loss_eur"] == pytest.approx(-prem * 5, abs=0.2)
            assert row["max_profit_eur"] == pytest.approx((width + prem) * 5, abs=0.2)
            assert row["roc"] == pytest.approx((width + prem) / (-prem), abs=1e-3)
        assert 0.0 <= row["pop"] <= 1.0
        assert row["accepted"] is True
        for leg in row["legs"]:
            assert leg["strike"] % 50 == 0


def test_con_rv_alta_aparecen_estructuras_de_debito(client):
    """Si la vol realizada esperada supera la implícita, el motor propone comprar."""
    body = {**BODY, "dax_rv": 0.32, "stoxx_rv": 0.30, "narrative": False}
    payload = client.post("/api/analyze", json=body).json()
    assert payload["markets"]["DAX"]["regime"]["bias"] == "comprar"
    assert payload["markets"]["DAX"]["realized_vol"]["source"] == "manual"
    kinds = {row["kind"] for row in payload["candidates"]["DAX"]}
    assert kinds & {"bull_call", "bear_put", "straddle", "strangle"}, kinds


def test_sin_rv_el_sesgo_asumido_es_vender(client):
    payload = client.post("/api/analyze", json=BODY).json()
    regime = payload["markets"]["DAX"]["regime"]
    assert regime["source"] == "assumed"
    assert regime["bias"] == "vender"
    # la mayoría serán de crédito; puede colarse algún débito por valor relativo del skew
    creditos = [r for r in payload["candidates"]["DAX"] if r["direction"] == "credit"]
    assert len(creditos) >= 2


def test_la_iv_con_coma_como_texto_se_rechaza(client):
    """Si la coma llega como texto a la API, 422 con motivo: nunca un número inventado."""
    r = client.post("/api/analyze", json={**BODY, "dax_iv": "20,5"})
    assert r.status_code == 422
    assert "float_parsing" in str(r.json()["detail"])


def test_la_iv_con_coma_en_cli_se_normaliza():
    """Regresión: 20,5 no debe convertirse en 205 (200%) ni en 20,5 (2050%)."""
    assert engine._parse_pairs(["DAX=20,5"], percent=True) == {"DAX": pytest.approx(0.205)}
    assert engine._parse_pairs(["DAX=20.5"], percent=True) == {"DAX": pytest.approx(0.205)}
    assert engine._parse_pairs(["DAX=0,205"], percent=True) == {"DAX": pytest.approx(0.205)}


def test_iv_manual_se_respeta_y_se_marca_como_tal(client):
    body = {**BODY, "dax_iv": 0.256}
    payload = client.post("/api/analyze", json=body).json()
    market = payload["markets"]["DAX"]
    assert market["atm_iv"]["value"] == pytest.approx(0.256)
    assert market["atm_iv"]["source"] == "manual"


def test_validacion_de_rangos(client):
    for bad in (
        {"dax_price": -1},
        {"dax_price": 0},
        {"dax_iv": 0},
        {"dax_iv": 10},
        {"expiry_type": "anual"},
        {"indices": []},
    ):
        r = client.post("/api/analyze", json={**BODY, **bad})
        assert r.status_code == 422, f"{bad} debería ser rechazado"


def test_sin_iv_y_sin_fallback_devuelve_422(client, monkeypatch):
    """Sin datos de Yahoo y sin IV manual: error explícito, nunca 20% silencioso."""
    monkeypatch.setattr(marketdata, "get_spot", lambda index, override=None: marketdata.Quote(25000.0, "manual") if index == "DAX" else marketdata.Quote(6000.0, "manual"))
    monkeypatch.setattr(marketdata, "get_atm_iv", lambda index, override=None: marketdata.Quote(None, "missing", note="sin IV"))
    monkeypatch.setattr(marketdata, "ALLOW_IV_FALLBACK", False)
    marketdata.clear_cache()
    r = client.post(
        "/api/analyze",
        json={"expiry_type": "semanal", "narrative": False, "source": "manual"},
    )
    assert r.status_code == 422
    assert "IV" in str(r.json()["detail"])


def test_fallback_iv_marcado_como_asumido(client, monkeypatch):
    monkeypatch.setattr(marketdata, "get_spot", lambda index, override=None: marketdata.Quote(25000.0 if index == "DAX" else 6000.0, "manual"))
    monkeypatch.setattr(marketdata, "get_atm_iv", lambda index, override=None: marketdata.Quote(None, "missing"))
    monkeypatch.setattr(marketdata, "ALLOW_IV_FALLBACK", True)
    marketdata.clear_cache()
    payload = client.post(
        "/api/analyze",
        json={"indices": ["DAX"], "narrative": False, "source": "manual"},
    ).json()
    assert payload["markets"]["DAX"]["atm_iv"]["source"] == "assumed"
    assert any("ASUMIDA" in w for w in payload["warnings"])


def test_auth_por_token(client, monkeypatch):
    monkeypatch.setattr(api, "APP_TOKEN", "secreto")
    assert client.get("/api/defaults").status_code == 401
    r = client.post("/api/analyze", json=BODY, headers={"X-App-Token": "secreto"})
    assert r.status_code == 200
    assert client.get("/api/health").status_code == 200      # health siempre abierto


def test_chat_sin_analisis_devuelve_409(client):
    r = client.post("/api/chat", json={"message": "hola", "session_id": "x"})
    assert r.status_code == 409


def test_chat_sin_api_key_devuelve_503(client, monkeypatch):
    client.post("/api/analyze", json={**BODY, "session_id": "s1"})
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    r = client.post("/api/chat", json={"message": "hola", "session_id": "s1"})
    assert r.status_code == 503


def test_sesiones_acotadas():
    api._SESSIONS.clear()
    for i in range(api.MAX_SESSIONS + 20):
        api._session(f"s{i}")
    assert len(api._SESSIONS) <= api.MAX_SESSIONS


def test_defaults_devuelve_precio_aunque_falte_la_iv(client, monkeypatch):
    """El formulario debe precargar el precio aunque la IV no esté disponible."""
    monkeypatch.setattr(marketdata, "get_spot", lambda index, override=None: marketdata.Quote(25000.0, "manual"))
    monkeypatch.setattr(marketdata, "get_atm_iv", lambda index, override=None: marketdata.Quote(None, "missing", note="sin IV en Yahoo"))
    marketdata.clear_cache()
    r = client.get("/api/defaults?source=manual")
    assert r.status_code == 200
    data = r.json()
    assert data["markets"]["DAX"]["spot"]["value"] == 25000.0
    assert data["markets"]["DAX"]["atm_iv"]["value"] is None
    assert any("DAX" in w and "IV" in w for w in data["warnings"])
    assert "DAX" in data["contracts"]


# --------------------------------------------------------------------------- #
# Fuente Eurex: cadena sintética, sin red (misma receta que test_eurex_data)
# --------------------------------------------------------------------------- #
def _cadena_sintetica(index, contract, r=0.025, now=None, closes=None):
    """ChainSnapshot con una superficie conocida: sustituye la llamada a Eurex."""
    from datetime import date

    from eurex_data import snapshot_from_rows
    from pricing import VolSurface, price

    expi = contract.expiry
    sesion = date(2026, 11, 30)
    spot = 25100.0 if index == "DAX" else 6100.0
    t = max((expi - sesion).days, 1) / 365.0
    surface = VolSurface(atm=0.22, skew=0.0217)
    rows = []
    tick = contract.spec.strike_interval
    for k in [spot * f for f in (0.94, 0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.04, 1.06)]:
        strike = round(k / tick) * tick
        for kind, cp in (("call", "C"), ("put", "P")):
            iv = surface.iv(spot, strike, t, r, contract.spec.q)
            rows.append({
                "Product": contract.spec.prefix, "CallPut": cp, "Strike": strike,
                "SettlementPrice": round(price(spot, strike, t, iv, r, contract.spec.q, kind), 2),
                "OptionsDelta": None,
            })
    return snapshot_from_rows(
        index, contract, rows, sesion.isoformat(), r, contract.spec.q,
        closes={sesion.isoformat(): spot},
    )


def test_por_defecto_usa_la_cadena_de_eurex(client, monkeypatch):
    monkeypatch.setattr(engine, "build_chain_snapshot", _cadena_sintetica)
    r = client.post("/api/analyze", json={"indices": ["DAX"], "narrative": False})
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload["source"] == "eurex"
    market = payload["markets"]["DAX"]
    assert market["spot"]["source"].startswith("eurex:ODAX")
    assert market["atm_iv"]["value"] == pytest.approx(0.22, abs=0.02)
    assert market["chain"]["strikes_with_iv"] >= 8
    contract = payload["contracts"]["DAX"]
    assert contract["data_source"] == "eurex"
    assert contract["session"] == "2026-11-30"
    assert contract["dte_days"] >= 1


def test_eurex_usa_el_settlement_como_prima_de_la_pata(client, monkeypatch):
    """El crédito sale del settlement real, no de un Black-Scholes paralelo."""
    monkeypatch.setattr(engine, "build_chain_snapshot", _cadena_sintetica)
    payload = client.post(
        "/api/analyze", json={"indices": ["DAX"], "narrative": False, "min_pop": 0.5}
    ).json()
    snap = _cadena_sintetica(*_contrato_dax())
    comprobadas = 0
    for row in payload["candidates"]["DAX"]:
        for leg in row["legs"]:
            real = snap.real_price(
                "call" if leg["kind"].lower().startswith("c") else "put", leg["strike"]
            )
            if real is not None:
                comprobadas += 1
                assert leg["price"] == pytest.approx(real, abs=0.01)
    assert comprobadas > 0, "ninguna pata cayó en un strike listado: el test no prueba nada"


def _contrato_dax():
    from eurex_calendar import select_contract

    contract = select_contract("DAX", "weekly")
    return "DAX", contract


def test_eurex_sin_cadena_devuelve_422(client, monkeypatch):
    from eurex_data import EurexChainError

    def _boom(*a, **k):
        raise EurexChainError("Eurex no publica cadenas con settlement para ODAX")

    monkeypatch.setattr(engine, "build_chain_snapshot", _boom)
    r = client.post("/api/analyze", json={"indices": ["DAX"], "narrative": False})
    assert r.status_code == 422
    assert "Eurex" in str(r.json()["detail"])


def test_defaults_eurex_trae_la_foto_del_settlement(client, monkeypatch):
    monkeypatch.setattr(api, "build_chain_snapshot", _cadena_sintetica)
    data = client.get("/api/defaults?source=eurex").json()
    dax = data["markets"]["DAX"]
    assert dax["spot"]["source"].startswith("eurex:ODAX")
    assert dax["atm_iv"]["value"] == pytest.approx(0.22, abs=0.02)
    assert data["contracts"]["DAX"]["data_source"] == "eurex"
    assert data["contracts"]["DAX"]["session"] == "2026-11-30"


def test_health_publica_las_fuentes(client):
    body = client.get("/api/health").json()
    assert body["sources"] == ["eurex", "manual"]
    assert body["default_source"] in body["sources"]
