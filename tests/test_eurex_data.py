"""Tests de la cadena real de Eurex: sin red, con settlement sintético.

Se genera una cadena con una superficie conocida (nivel + skew), se pasa por la
misma ruta que usa el API (filas GraphQL) y se comprueba que la IV por strike
vuelve a la superficie de origen. Si esto falla, el crédito que enseña la app no
es el del mercado.
"""
from __future__ import annotations

from datetime import date

import pytest

import eurex_data as ed
from eurex_calendar import Contract
from pricing import VolSurface, price

EXPIRY = date(2026, 12, 4)
SESSION = date(2026, 11, 30)
API_DATE = "2026-12-01"
R, Q = 0.025, 0.0
CLOSE = 25100.0
T = (EXPIRY - SESSION).days / 365.0


def _rows(spot=CLOSE, surface=None, strikes=None, t_years=T):
    """Cadena sintética coherente: BS con la superficie que queremos recuperar."""
    surface = surface or VolSurface(atm=0.22, skew=0.0217)
    strikes = strikes or [24000, 24200, 24400, 24600, 24800, 24900, 25000, 25100,
                          25200, 25400, 25600, 25800, 26000]
    rows = []
    for k in strikes:
        iv = surface.iv(spot, k, t_years, R, Q)
        for kind, cp in (("call", "C"), ("put", "P")):
            rows.append({
                "Product": "ODAX",
                "Contract": f"ODAX SI {EXPIRY:%Y%m%d} CS EU {cp} {k} 0",
                "CallPut": cp,
                "Strike": k,
                "ExpirationDate": EXPIRY.isoformat(),
                "SettlementPrice": round(price(spot, k, t_years, iv, R, Q, kind), 2),
                "OptionsDelta": None,
            })
    return rows


def _contract(kind="weekly", week=1):
    return Contract("DAX", EXPIRY, kind, week)


def _closes():
    return {"2026-11-25": CLOSE - 420, "2026-11-26": CLOSE - 210,
            "2026-11-27": CLOSE - 95, "2026-11-30": CLOSE,
            "2026-12-01": CLOSE + 180}


def _snap(rows=None, closes=None, spot=CLOSE):
    rows = _rows(spot=spot) if rows is None else rows
    if closes is None:
        closes = _closes()
    return ed.snapshot_from_rows("DAX", _contract(), rows, API_DATE, R, Q, closes=closes)


# --------------------------------------------------------------------------- #
# La IV recuperada es la de la superficie de partida
# --------------------------------------------------------------------------- #
def test_iv_por_strike_recupera_la_superficie():
    surface = VolSurface(atm=0.22, skew=0.0217)
    snap = _snap()
    assert snap.atm == pytest.approx(0.22, abs=0.01)
    for strike in (24400, 25000, 25600):
        esperada = surface.iv(CLOSE, strike, T, R, Q)
        assert snap.ivs[strike] == pytest.approx(esperada, abs=0.006)


def test_skew_real_ordenado():
    """Put baja más cara que el ATM; call alta más barata: el skew no está invertido."""
    snap = _snap()
    assert snap.ivs[24400] > snap.atm > snap.ivs[25800]


def test_forward_implicito_por_paridad():
    snap = _snap()
    esperado = CLOSE * (1 + 0.0) ** 1  # q=0, r·T pequeño
    assert snap.forward == pytest.approx(esperado, rel=0.002)


def test_sesion_inferida_por_el_forward():
    snap = _snap()
    assert snap.session == SESSION
    assert snap.session_inferred is True
    assert snap.dte_days == pytest.approx(4.0)


def test_sin_cierres_avisa_y_usa_el_forward():
    snap = _snap(closes={})
    assert snap.session_inferred is False
    assert snap.session == SESSION          # día de negociación anterior a la consulta
    assert any("no verificada" in w for w in snap.warnings)


def test_no_fecha_el_settlement_con_un_cierre_viejo():
    """Regresión del 2026-12-03: el STOXX salía al 8 % porque la sesión se fechó
    dos semanas atrás. En un índice plano un cierre viejo reproduce el forward
    con un error aún menor que el del día hábil anterior, y alargaba el DTE: la
    IV se resolvía con una T falsa.
    """
    t_viejo = (EXPIRY - date(2026, 11, 17)).days / 365.0
    closes = dict(_closes())
    closes["2026-11-17"] = CLOSE * 2.718281828459045 ** (-(R - Q) * t_viejo)  # ajuste exacto
    fit = ed._infer_session(EXPIRY, CLOSE, R, Q, closes, api_day=date(2026, 12, 1))
    assert fit is not None and fit["session"] == SESSION.isoformat()
    snap = _snap(closes=closes)
    assert snap.session == SESSION
    assert snap.dte_days == pytest.approx(4.0)


def test_el_cierre_del_dia_de_la_consulta_no_es_la_sesion():
    """El settlement es EOD del día anterior: el cierre de hoy (intradía en Yahoo)
    no puede fechar la cadena aunque ajuste mejor."""
    closes = dict(_closes())
    closes["2026-12-01"] = CLOSE * 1.002      # el mejor ajuste de todos
    snap = _snap(closes=closes)
    assert snap.session == SESSION


# --------------------------------------------------------------------------- #
# Precios reales y descartes
# --------------------------------------------------------------------------- #
def test_precio_real_es_el_settlement():
    rows = _rows()
    snap = _snap(rows=rows)
    esperado = next(r["SettlementPrice"] for r in rows
                    if r["CallPut"] == "P" and r["Strike"] == 24800)
    assert snap.real_price("put", 24800) == esperado
    assert snap.real_price("call", 24800) is not None
    assert snap.real_price("put", 12345) is None          # strike no listado


def test_cadena_vacia_falla():
    with pytest.raises(ed.EurexChainError, match="no publica cadenas"):
        _snap(rows=[])


def test_cadena_sin_pares_no_da_forward():
    rows = [r for r in _rows() if r["CallPut"] == "C"]
    with pytest.raises(ed.EurexChainError, match="call y put"):
        _snap(rows=rows)


def test_primas_no_operables_se_descartan():
    rows = _rows()
    for row in rows:
        if row["Strike"] == 25000:      # en el dinero con una prima irrisoria: IV no creíble
            row["SettlementPrice"] = 0.02
        if row["Strike"] == 26000:      # serie sin liquidar
            row["SettlementPrice"] = 0
    snap = _snap(rows=rows)
    assert 25000 not in snap.ivs
    assert 26000 not in snap.ivs
    assert 25000 in snap.strikes        # el precio existe; la IV no es utilizable
    assert 26000 not in snap.strikes    # precio 0: ni entra en la cadena
    assert any("descartadas" in w for w in snap.warnings)


def test_paridad_dispare_usa_el_lado_fuera_del_dinero():
    surface = VolSurface(atm=0.22, skew=0.0217)
    rows = []
    for row in _rows(surface=surface):
        if row["Strike"] == 25600 and row["CallPut"] == "C":
            # call 15 puntos de vol por encima: la paridad no cuadra
            row["SettlementPrice"] = round(
                price(CLOSE, 25600, T, surface.iv(CLOSE, 25600, T, R, Q) + 0.15, R, Q, "call"), 2
            )
        rows.append(row)
    snap = _snap(rows=rows)
    assert any("dispar" in w for w in snap.warnings)
    # con la paridad rota manda el lado fuera del dinero, que aquí es la call
    esperada = surface.iv(CLOSE, 25600, T, R, Q) + 0.15
    assert snap.ivs[25600] == pytest.approx(esperada, abs=0.02)


def test_iv_interpola_entre_strikes_listados():
    snap = _snap()
    medio = snap.iv(snap.spot, 24500, T, R, Q)
    assert min(snap.ivs[24400], snap.ivs[24600]) <= medio <= max(snap.ivs[24400], snap.ivs[24600])
    # fuera de la malla se queda plana (no extrapola pendientes absurdas)
    assert snap.iv(snap.spot, 9000, T, R, Q) == pytest.approx(snap.ivs[min(snap.ivs)], abs=1e-12)


def test_to_dict_publica_de_donde_sale_el_dato():
    info = _snap().to_dict()
    assert info["source"] == "eurex:ODAX"
    assert info["session"] == SESSION.isoformat()
    assert info["strikes_with_iv"] >= 10


# --------------------------------------------------------------------------- #
# Red: solo por el transporte inyectado
# --------------------------------------------------------------------------- #
def test_chain_usa_el_transporte_y_no_inventa(monkeypatch):
    ed.clear_cache()
    payload = {"data": {"Contracts": {"date": API_DATE, "data": _rows()}}}
    monkeypatch.setattr(ed, "_post", lambda body, **kw: payload)
    fecha, rows = ed.chain("ODAX", EXPIRY.isoformat())
    assert fecha == API_DATE and len(rows) == 26


def test_chain_cachea_la_llamada(monkeypatch):
    ed.clear_cache()
    llamadas = []
    payload = {"data": {"Contracts": {"date": API_DATE, "data": _rows()}}}

    def _fake(body, **kw):
        llamadas.append(body)
        return payload

    monkeypatch.setattr(ed, "_post", _fake)
    ed.chain("ODAX", EXPIRY.isoformat())
    ed.chain("ODAX", EXPIRY.isoformat())
    assert len(llamadas) == 1
    ed.clear_cache()


def test_error_graphql_se_propaga(monkeypatch):
    ed.clear_cache()
    monkeypatch.setattr(ed, "_post", lambda body, **kw: {"errors": [{"message": "cuota"}]})
    with pytest.raises(ed.EurexChainError, match="cuota"):
        ed.chain("ODAX", EXPIRY.isoformat())
