"""Cadena real de Eurex → superficie de volatilidad por strike.

Fuente: API de reference data de Deutsche Börse (GraphQL), la misma que usa el
seguimiento de la cartera. Publica el **settlement EOD** de todas las series
listadas de un producto y un vencimiento, con `SettlementPrice` y
`OptionsDelta`. La clave anónima la publica Eurex; `EUREX_API_KEY` la sustituye
si se quiere más cuota.

Qué aporta frente al modo manual:
  * el precio de cada pata es el **settlement real** de ese strike, no un
    Black-Scholes con una IV plana;
  * la IV se resuelve **por strike** contra el forward implícito por paridad
    put-call, así que hay skew de verdad y no una pendiente paramétrica;
  * el spot y la sesión salen del propio settlement: se busca la fecha cuyo
    cierre de Yahoo reproduce el forward (la API devuelve el settlement de la
    sesión anterior con la fecha de consulta, no la del settlement).

Un producto del API cubre **todas** sus expiraciones (mensuales y semanales):
`chain("ODAX", "2026-12-04")` devuelve la semanal. Los códigos de trading de
las semanales (`ODX1`..`ODX5`) no existen en este API: comprobado, 0 filas.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from eurex_calendar import Contract, previous_trading_day
from pricing import implied_vol

logger = logging.getLogger("eurex-data")

API_URL = "https://api.developer.deutsche-boerse.com/eurex-prod-graphql/"
PUBLIC_API_KEY = "68cdafd2-c5c1-49be-8558-37244ab4f513"
CACHE_TTL = float(os.getenv("EUREX_CACHE_TTL", "900"))
INFER_SESSION = os.getenv("EUREX_INFER_SESSION", "1") == "1"

# Límites de cordura para una IV resuelta del settlement. Fuera de esto el
# precio no es una prima negociable (serie muerta, sin horquilla o con el
# settlement clavado en el límite europeo) y ese strike se descarta.
MIN_IV, MAX_IV = 0.03, 2.5
# Diferencia máxima (en vol) entre la IV de la call y la de la put del mismo
# strike antes de considerar que la paridad no cuadra y quedarse con un lado.
PARITY_TOL = 0.08

Q_CHAIN = (
    "query Chain($filter: ContractsFilter!){Contracts(filter:$filter){date data{"
    "Product Contract ISIN CallPut Strike ExpirationDate LastTradingDate "
    "ContractSize ExerciseStyle SettlementType SettlementPrice OptionsDelta}}}"
)


class EurexChainError(RuntimeError):
    """La cadena no se pudo leer o no sirve para valorar."""


def _api_key() -> str:
    return os.environ.get("EUREX_API_KEY") or PUBLIC_API_KEY


def _post(body: dict, timeout: int = 25, attempts: int = 3) -> dict:
    """POST al GraphQL de Deutsche Börse. Inyectable: los tests lo sustituyen."""
    data = json.dumps(body).encode()
    last: Exception | None = None
    for i in range(attempts):
        req = urllib.request.Request(
            API_URL,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-DBP-APIKEY": _api_key(),
                "Accept": "application/json",
                "User-Agent": "dax-stoxx-spreads/2.3",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return json.loads(fh.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(1.2 * (i + 1))
    raise EurexChainError(f"sin respuesta del API de Eurex tras {attempts} intentos: {last}")


def _rows(payload: dict, root: str) -> tuple[str | None, list[dict]]:
    if "errors" in payload:
        msg = "; ".join(str(e.get("message")) for e in payload["errors"] or [])
        raise EurexChainError(f"GraphQL: {msg}")
    node = (payload.get("data") or {}).get(root) or {}
    return node.get("date"), node.get("data") or []


_cache: dict[tuple[str, str], tuple[float, dict]] = {}


def chain(product: str, expiry: str) -> tuple[str | None, list[dict]]:
    """(fecha de la consulta, filas) del settlement de un producto + vencimiento."""
    key = (product.upper(), expiry)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]["date"], hit[1]["rows"]
    body = {
        "query": Q_CHAIN,
        "variables": {
            "filter": {
                "Product": {"eq": product.upper()},
                "ProductLine": {"eq": "O"},
                "ExpirationDate": {"eq": expiry},
            }
        },
    }
    date, rows = _rows(_post(body), "Contracts")
    payload = {"date": date, "rows": rows}
    _cache[key] = (time.time(), payload)
    return date, rows


def clear_cache() -> None:
    _cache.clear()


def _quotes(rows: list[dict]) -> dict[float, dict[str, dict]]:
    """{strike: {"C" | "P": {"px", "delta"}}} solo con settlement positivo."""
    out: dict[float, dict[str, dict]] = {}
    for row in rows:
        px = row.get("SettlementPrice")
        kind = (row.get("CallPut") or "").upper()
        if px is None or float(px) <= 0 or kind not in ("C", "P"):
            continue
        out.setdefault(float(row["Strike"]), {})[kind] = {
            "px": float(px),
            "delta": row.get("OptionsDelta"),
        }
    return out


def implied_forward(quotes: dict[float, dict[str, dict]], r: float, t_years: float) -> float | None:
    """F = K + e^{rT}(C − P), mediana de los strikes que tienen call y put."""
    t_years = max(t_years, 1e-6)
    fwd = {
        k: k + np.exp(r * t_years) * (v["C"]["px"] - v["P"]["px"])
        for k, v in quotes.items()
        if "C" in v and "P" in v
    }
    if not fwd:
        return None
    med = statistics.median(fwd.values())
    near = [f for k, f in fwd.items() if abs(k - med) <= 0.03 * med] or list(fwd.values())
    return float(statistics.median(near))


def _yahoo_closes(index: str, symbols: dict[str, str], timeout: int = 20) -> dict[str, float]:
    """Cierres diarios de Yahoo (fecha ISO → cierre). Sirve para fechar el settlement."""
    symbol = symbols.get(index)
    if not symbol:
        return {}
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1mo"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as fh:
            res = json.load(fh)["chart"]["result"][0]
    except Exception as exc:  # red caída, 429, formato distinto…
        logger.info("Yahoo no dio cierres para %s: %s", index, exc.__class__.__name__)
        return {}
    out: dict[str, float] = {}
    closes = res["indicators"]["quote"][0]["close"]
    for stamp, close in zip(res["timestamp"], closes, strict=False):
        if close:
            day = dt.datetime.fromtimestamp(stamp, dt.UTC).date().isoformat()
            out[day] = float(close)
    return out


def _infer_session(
    expiry: dt.date,
    forward: float,
    r: float,
    q: float,
    closes: dict[str, float],
    api_day: dt.date | None = None,
    max_days_back: int = 7,
) -> dict | None:
    """Fecha del settlement y cierre que lo explica.

    El API sirve el settlement EOD de la **última sesión cerrada**, así que la
    fecha candidata es `previous_trading_day(api_day)` y basta comprobar que su
    cierre reproduce el forward. Solo si no lo reproduce (consulta hecha después
    de que se publique el settlement del propio día) se busca en los días
    anteriores.

    Nunca se acepta un cierre de más de `max_days_back` días: en un índice plano
    un cierre de hace dos semanas puede reproducir el forward por casualidad,
    alarga el DTE y la IV se resuelve con una T falsa muy por debajo de la real
    (STOXX: 8 % publicado frente a ~15 % de mercado, 2026-12-03: eligió el 5-nov
    para un vencimiento a 16 días).
    """

    def _err(d: dt.date, close: float) -> dict:
        t = max((expiry - d).days, 0) / 365.0
        expected = close * np.exp((r - q) * t)
        return {"session": d.isoformat(), "spot_close": round(close, 2),
                "err": abs(forward - expected) / expected}

    cand: list[tuple[dt.date, float]] = []
    for day, close in closes.items():
        try:
            d = dt.date.fromisoformat(day)
        except ValueError:
            continue
        if d >= expiry:
            continue
        if api_day is not None and (d > api_day or (api_day - d).days > max_days_back):
            continue
        cand.append((d, close))
    if not cand:
        return None

    mejor: dict | None = None
    if api_day is not None:
        prev = previous_trading_day(api_day)
        for d, close in cand:
            if d == prev:
                fit = _err(d, close)
                if fit["err"] <= 0.01:
                    return fit
                mejor = fit          # último recurso: la sesión esperada
    for d, close in sorted(cand, reverse=True):   # a igual error, la más reciente
        fit = _err(d, close)
        if mejor is None or fit["err"] < mejor["err"]:
            mejor = fit
    return mejor


@dataclass
class ChainSnapshot:
    """Cadena de un vencimiento con IV por strike y precios reales.

    Se comporta como `pricing.VolSurface` (`atm`, `iv(...)`) para que el motor
    de estructuras no cambie, y añade `real_price(...)` con el settlement de
    cada pata.
    """

    index: str
    product: str
    expiry: dt.date
    session: dt.date
    spot: float
    forward: float
    dte_days: float
    atm: float
    strikes: dict[float, dict[str, dict]] = field(default_factory=dict)
    ivs: dict[float, float] = field(default_factory=dict)
    session_inferred: bool = True
    skew: float = 0.0          # compatibilidad de interfaz; aquí el skew es el real
    min_iv: float = MIN_IV
    max_iv: float = MAX_IV
    warnings: list[str] = field(default_factory=list)

    # -- interfaz VolSurface -------------------------------------------------
    def with_atm(self, atm: float) -> ChainSnapshot:
        self.atm = float(atm)
        return self

    def iv(self, S: float, K: float, T: float, r: float, q: float) -> float:
        """IV interpolada por strike sobre los puntos reales (extremos planos).

        Ignora `S`/`T` a propósito: la cadena es de **un** vencimiento y su
        forward es el implícito del settlement. Los llamantes del motor pasan
        justamente ese spot y ese T, así que el resultado es el mismo.
        """
        if not self.ivs:
            return self.atm
        if K in self.ivs:
            return self.ivs[K]
        ks = np.array(sorted(self.ivs))
        vs = np.array([self.ivs[k] for k in ks])
        return float(np.interp(K, ks, vs))

    def real_price(self, kind: str, strike: float) -> float | None:
        """Settlement real de esa pata, si el strike está listado."""
        row = self.strikes.get(float(strike)) or {}
        got = row.get("C" if kind == "call" else "P")
        return None if not got else float(got["px"])

    def real_delta(self, kind: str, strike: float) -> float | None:
        row = self.strikes.get(float(strike)) or {}
        got = row.get("C" if kind == "call" else "P")
        return None if not got or got.get("delta") is None else float(got["delta"])

    # -- trazabilidad --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "source": f"eurex:{self.product}",
            "product": self.product,
            "expiry": self.expiry.isoformat(),
            "session": self.session.isoformat(),
            "session_inferred": self.session_inferred,
            "spot": round(self.spot, 2),
            "forward": round(self.forward, 2),
            "dte_days": round(self.dte_days, 3),
            "atm_iv_pct": round(self.atm * 100, 2),
            "strikes_listed": len(self.strikes),
            "strikes_with_iv": len(self.ivs),
            "warnings": self.warnings,
        }


def snapshot_from_rows(
    index: str,
    contract: Contract,
    rows: list[dict],
    api_date: str | None,
    r: float,
    q: float,
    closes: dict[str, float] | None = None,
) -> ChainSnapshot:
    """Construye la foto de la cadena a partir de las filas del API (sin red)."""
    product = contract.spec.prefix        # ODAX / OESX cubren también las semanales
    quotes = _quotes(rows)
    if not quotes:
        raise EurexChainError(
            f"Eurex no publica cadenas con settlement para {product} {contract.expiry.isoformat()}"
        )

    # 1) sesión: la del último cierre publicado (día hábil anterior a la consulta)
    api_day = _api_day(api_date)
    t_hint = max((contract.expiry - api_day).days, 1) / 365.0
    forward = implied_forward(quotes, r, t_hint)
    if forward is None:
        raise EurexChainError(
            f"{product} {contract.expiry.isoformat()}: ninguna serie tiene call y put a la vez"
        )

    warnings: list[str] = []
    session: dt.date
    spot: float
    inferred = False
    closes = closes if closes is not None else (
        _yahoo_closes(index, {index: contract.spec.yahoo_price}) if INFER_SESSION else {}
    )
    fit = (
        _infer_session(contract.expiry, forward, r, q, closes, api_day=api_day)
        if closes
        else None
    )
    if fit and fit["err"] <= 0.01:
        session = dt.date.fromisoformat(fit["session"])
        spot = float(fit["spot_close"])
        inferred = True
        if session < previous_trading_day(api_day):
            warnings.append(
                f"{index}: el settlement no es del día hábil anterior a la consulta "
                f"({previous_trading_day(api_day).isoformat()}); se fecha en {session.isoformat()}"
            )
    else:
        session = previous_trading_day(api_day)
        spot = float(forward * np.exp(-(r - q) * max((contract.expiry - session).days, 1) / 365.0))
        warnings.append(
            f"{index}: sesión del settlement no verificada contra Yahoo"
            + (f" (mejor ajuste {fit['err'] * 100:.1f} %)" if fit else "")
            + f"; se toma {session.isoformat()} y el spot sale del forward"
        )

    # 2) T y forward definitivos con la sesión buena: se repite la paridad
    dte_days = max((contract.expiry - session).days, 1)
    t_years = dte_days / 365.0
    forward = implied_forward(quotes, r, t_years) or forward
    spot_eff = float(forward * np.exp(-(r - q) * t_years))
    if inferred:
        # el cierre de Yahoo y el forward implícito deben coincidir; si no, manda el forward
        if abs(spot_eff - spot) / spot > 0.003:
            warnings.append(
                f"{index}: cierre de Yahoo {spot:.2f} y forward implícito {spot_eff:.2f} "
                "difieren más del 0,3 %; se valora con el forward"
            )
    else:
        spot = spot_eff

    # 3) IV por strike
    ivs: dict[float, float] = {}
    dropped = 0
    parity_bad = 0
    for strike, legs in quotes.items():
        solved: dict[str, float] = {}
        for kind, key in (("call", "C"), ("put", "P")):
            if key not in legs:
                continue
            iv = implied_vol(legs[key]["px"], spot_eff, strike, t_years, r, q, kind)
            if iv is None or not (MIN_IV < iv < MAX_IV):
                dropped += 1
                continue
            solved[kind] = iv
        if not solved:
            continue
        if len(solved) == 2 and abs(solved["call"] - solved["put"]) > PARITY_TOL:
            parity_bad += 1
            # fuera del dinero manda el lado OTM; en el dinero, la media
            solved = {"call": solved["call"]} if strike > forward else {"put": solved["put"]}
        ivs[strike] = float(np.mean(list(solved.values())))

    if len(ivs) < 4:
        raise EurexChainError(
            f"{product} {contract.expiry.isoformat()}: solo {len(ivs)} strikes con IV utilizable "
            f"({len(quotes)} listados) — settlement no operable"
        )
    if dropped:
        warnings.append(f"{index}: {dropped} primas descartadas (IV fuera de rango o precio ≤ 0)")
    if parity_bad:
        warnings.append(
            f"{index}: {parity_bad} strikes con IV de call y put dispares > {PARITY_TOL:.2f}; "
            "se usa el lado fuera del dinero"
        )

    atm = float(np.interp(forward, sorted(ivs), [ivs[k] for k in sorted(ivs)]))
    return ChainSnapshot(
        index=index,
        product=product,
        expiry=contract.expiry,
        session=session,
        spot=spot_eff,
        forward=forward,
        dte_days=float(dte_days),
        atm=atm,
        strikes=quotes,
        ivs=ivs,
        session_inferred=inferred,
        warnings=warnings,
    )


def _api_day(api_date: str | None) -> dt.date:
    """Fecha de la consulta del API (no del settlement). Hoy si no viene."""
    if api_date:
        try:
            return dt.date.fromisoformat(api_date[:10])
        except ValueError:
            pass
    return dt.date.today()


def build_chain_snapshot(
    index: str,
    contract: Contract,
    r: float,
    now: dt.datetime | None = None,
    closes: dict[str, float] | None = None,
) -> ChainSnapshot:
    """Cadena real del vencimiento pedido, lista para el motor de estructuras."""
    product = contract.spec.prefix
    api_date, rows = chain(product, contract.expiry.isoformat())
    return snapshot_from_rows(index, contract, rows, api_date, r, contract.spec.q, closes=closes)
