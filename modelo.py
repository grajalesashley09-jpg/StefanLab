"""StefanLab: conducción 1D con entalpía conservativa; SI internamente.
Densidad común a ambas fases: se omite expansión y movimiento del líquido.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import erf
import pandas as pd

@dataclass(frozen=True)
class Parametros:
    altura_mm: float = 3.0
    placa_c: float = -10.0
    inicial_c: float = 10.0
    ambiente_c: float = 23.0
    h_aire: float = 0.0
    duracion_s: float = 180.0
    celdas: int = 60
    rho: float = 1000.0
    cp_hielo: float = 2100.0
    cp_agua: float = 4180.0
    k_hielo: float = 2.22
    k_agua: float = 0.58
    latente: float = 334000.0

    def validar(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Todos los parámetros deben ser finitos.')
        if not (0 < self.altura_mm <= 50 and self.placa_c < 0 and self.inicial_c >= 0):
            raise ValueError('Altura positiva ≤50 mm, placa <0 °C y agua inicial ≥0 °C.')
        if not (0 < self.duracion_s <= 3600 and 10 <= self.celdas <= 240 and self.h_aire >= 0):
            raise ValueError('Duración 0–3600 s; malla 10–240; convección no negativa.')
        if any(getattr(self, key) <= 0 for key in ['rho','cp_hielo','cp_agua','k_hielo','k_agua','latente']):
            raise ValueError('Las propiedades termofísicas deben ser positivas.')


def estado(h, p):
    """Entalpía específica referida al hielo a 0 °C, J/kg."""
    h = np.asarray(h)
    f = np.clip(h / p.latente, 0, 1)
    T = np.where(h < 0, h / p.cp_hielo,
                 np.where(h > p.latente, (h-p.latente)/p.cp_agua, 0.0))
    k = p.k_hielo*(1-f) + p.k_agua*f
    return T, f, k


def referencia(p, t):
    """Neumann monofásico semiinfinito, agua a 0 °C, placa constante.
    Retorna NaN después de alcanzar la altura de referencia: no simula enfriamiento posterior.
    """
    p.validar()
    ste = p.cp_hielo*(-p.placa_c)/p.latente
    lam = brentq(lambda x: x*np.exp(x*x)*erf(x)-ste/np.sqrt(np.pi), 1e-10, 8.)
    alpha = p.k_hielo/(p.rho*p.cp_hielo)
    tf = (p.altura_mm/1000/(2*lam))**2/alpha
    t = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError('Tiempos no negativos y finitos.')
    s = 2000*lam*np.sqrt(alpha*t)
    return np.where(t <= tf, s, np.nan), tf, lam


def simular(p):
    p.validar()
    n = int(p.celdas)
    dz = p.altura_mm/1000/n
    z = (np.arange(n)+.5)*dz
    h0 = np.full(n, p.latente+p.cp_agua*p.inicial_c)
    def rhs(t, y):
        T, f, k = estado(y[:n], p)
        q = np.zeros(n+1)  # flujo positivo hacia arriba (W/m²)
        q[0] = -(T[0]-p.placa_c)/(dz/(2*k[0]))
        k_face = 2*k[:-1]*k[1:]/(k[:-1]+k[1:])
        q[1:n] = -k_face*np.diff(T)/dz
        # Resistencia de media celda + película convectiva, sin radiación.
        q[-1] = 0 if p.h_aire == 0 else (T[-1]-p.ambiente_c)/(dz/(2*k[-1])+1/p.h_aire)
        dh = (q[:-1]-q[1:])/(p.rho*dz)
        return np.r_[dh, q[-1]-q[0]]  # energía neta extraída J/m²
    def jac(t, y):
        # Diferencias finitas con perturbación acotada: evita crecimiento
        # artificial del factor de perturbación en la meseta isotérmica.
        base = rhs(t,y)
        J = np.zeros((n+1,n+1))
        for j in range(n):
            step = max(abs(y[j])*1e-6, 1e-3)
            shifted = y.copy(); shifted[j] += step
            J[:,j] = (rhs(t,shifted)-base)/step
        return J
    times = np.linspace(0, p.duracion_s, 361)
    sol = solve_ivp(rhs, (0,p.duracion_s), np.r_[h0,0.], method='BDF',
                    t_eval=times, jac=jac, rtol=2e-6, atol=1e-3, max_step=p.duracion_s/120)
    if not sol.success or len(sol.t) != len(times):
        raise RuntimeError('El integrador no completó el cálculo: '+sol.message)
    T,f,k = estado(sol.y[:n],p)
    # Espesor equivalente: integral de fracción sólida. No es el perfil exterior de la gota.
    s = dz*np.sum(1-f,axis=0)*1000
    energy = p.rho*dz*np.sum(sol.y[:n],axis=0)
    residual = energy-energy[0]+sol.y[-1]
    return dict(t=sol.t,z_mm=z*1000,T=T,f=f,s_mm=s,
                energia_extraida=sol.y[-1],residuo_energia=residual,
                parametros=asdict(p))


def tabla(r):
    return pd.DataFrame({'tiempo_s':r['t'],'espesor_equivalente_mm':r['s_mm'],
        'fraccion_solida_media':1-r['f'].mean(axis=0),
        'energia_extraida_J_m2':r['energia_extraida'],
        'residuo_balance_J_m2':r['residuo_energia']})


def leer_experimento(source, altura_mm):
    df = pd.read_csv(source)
    required=['tiempo_s','frente_mm']
    if not set(required).issubset(df.columns):
        raise ValueError('El CSV debe contener tiempo_s y frente_mm.')
    cols=required+(['incertidumbre_mm'] if 'incertidumbre_mm' in df else [])
    for c in cols:
        df[c]=pd.to_numeric(df[c], errors='raise')
    if len(df)<2 or not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError('Se necesitan al menos dos filas numéricas finitas, sin celdas vacías.')
    if (df.tiempo_s<0).any() or ((df.frente_mm<0)|(df.frente_mm>altura_mm)).any():
        raise ValueError('Tiempo no negativo; frente entre cero y la altura del dominio.')
    if 'incertidumbre_mm' in df and (df.incertidumbre_mm<0).any():
        raise ValueError('La incertidumbre no puede ser negativa.')
    if df.tiempo_s.duplicated().any():
        raise ValueError('Hay tiempos duplicados: cargue un ensayo por archivo.')
    return df.sort_values('tiempo_s').reset_index(drop=True)


def comparar(df,r,origen_s=0):
    """t_modelo=t_video-origen_s; no extrapola ni ajusta parámetros automáticamente."""
    out=df.copy()
    out['tiempo_modelo_s']=out.tiempo_s-origen_s
    mask=(out.tiempo_modelo_s>=0)&(out.tiempo_modelo_s<=r['t'][-1])
    out['modelo_mm']=np.nan
    out.loc[mask,'modelo_mm']=np.interp(out.loc[mask,'tiempo_modelo_s'],r['t'],r['s_mm'])
    out['residuo_mm']=out.frente_mm-out.modelo_mm
    residual=out.loc[mask,'residuo_mm'].to_numpy()
    metrics={'n':len(residual),'excluidos':int((~mask).sum())}
    if len(residual):
        metrics.update(rmse_mm=float(np.sqrt(np.mean(residual**2))),mae_mm=float(np.mean(abs(residual))),sesgo_mm=float(np.mean(residual)))
    return out,metrics
