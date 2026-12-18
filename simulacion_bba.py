#!/usr/bin/env python3
"""
Simulación del sistema de control ABR basado en buffer (BBA) de Netflix
TFI Teoría de Control - UTN FRBA

Modelo: versión final del paper (BBA-Others), Huang et al., SIGCOMM 2014.
  - Mapa de chunks con reservorio, colchón y reservorio superior
  - Barreras de cambio Rate+ / Rate- (histéresis)
  - Lookahead (solo para subir de tasa)
  - Reservorio dinámico (solo crece), acotado entre 8 y 140 s
  - Fase de arranque con estimación de capacidad (umbral 0,875·V -> 0,5·V)

Uso:
  python simulacion_bba.py                      # tablero interactivo en tiempo real
  python simulacion_bba.py --escenario caida    # corre un escenario sin ventana y guarda un PNG
  Escenarios: arranque, caida, corte, saturacion, vbr, todos

Requisitos: Python 3.9+, numpy, matplotlib
"""

import argparse
import csv
import math
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np

# ---------------------------------------------------------------------------
# Constantes del sistema (valores del paper)
# ---------------------------------------------------------------------------
V = 4.0                     # duración de un chunk [s]
BMAX = 240.0                # tamaño del buffer del reproductor web [s]
TASAS = [235, 375, 560, 750, 1050, 1750, 2350, 3000]   # escalera de tasas [kb/s]
RMIN, RMAX = TASAS[0], TASAS[-1]
RES_MIN, RES_MAX = 8.0, 140.0    # cotas del reservorio dinámico [s]
HORIZONTE_RES = 480.0             # ventana para calcular el reservorio [s]
LOOKAHEAD_MAX = 60                # chunks
DT = 0.05                         # paso de integración [s]
MUESTREO = 0.5                    # período de registro del historial [s]
VENTANA = 600.0                   # segundos visibles en el tablero
N_CHUNKS = 6000                   # largo del video simulado (se repite)
THETA_RUIDO = 8.0                 # tiempo de correlación del ruido de red [s]
K_RUIDO = math.sqrt(2 * DT / THETA_RUIDO)   # factor de difusión del ruido por paso


@dataclass
class Parametros:
    capacidad_base: float = 1750.0     # kb/s
    variabilidad: float = 0.10         # desvío relativo del ruido de red
    reservorio: float = 30.0           # reservorio mínimo fijado por el usuario [s]
    colchon: float = 126.0             # largo del colchón [s]
    velocidad: float = 10.0            # veces el tiempo real
    arranque: bool = True              # lógica de arranque (prealimentación)
    lookahead: bool = True
    reservorio_dinamico: bool = True
    vbr: bool = True                   # chunks de tamaño variable
    continuo: bool = False             # tasa continua (modelo lineal ideal, sin escalera)
    semilla: int = 7


# ---------------------------------------------------------------------------
# Modelo del sistema
# ---------------------------------------------------------------------------
class SimuladorBBA:
    """Lazo cerrado: controlador BBA + actuador (descarga) + proceso (red y buffer)."""

    def __init__(self, params: Parametros):
        self.p = params
        self.reiniciar()

    # ----- estado inicial -------------------------------------------------
    def reiniciar(self):
        self.rng = np.random.default_rng(self.p.semilla)
        self.vbr_base = self._generar_vbr()
        self.vbr_extra = np.ones(N_CHUNKS)
        self.t = 0.0
        self.B = 0.0                     # ocupación del buffer [s]
        self.cola = deque()              # chunks en el buffer: [tasa, segundos sin reproducir]
        self.R_vista = 0.0               # tasa del chunk que se está reproduciendo [kb/s]
        self.reproduciendo = False
        self.en_rebuffer = False
        self.rebuffers = 0
        self.cambios_tasa = 0
        self.idx = 0                     # índice de la tasa actual en la escalera
        self.R = float(RMIN)             # tasa del chunk en curso [kb/s]
        self.k = 0                       # próximo chunk a descargar
        self.descargando = False
        self.restante = 0.0              # kb que faltan del chunk en curso
        self.tam_actual = 0.0
        self.t_inicio = 0.0
        self.esperando_lugar = False
        self.fase_arranque = self.p.arranque
        self.r_dinamico = 0.0
        self.ruido = 0.0                 # ruido de red (proceso de Ornstein-Uhlenbeck en log)
        self.factor_caida = 1.0
        self.fin_corte = -1.0
        self.ultimo_dB = None
        self.ultima_c = None
        self.eventos = deque(maxlen=9)
        self.marcas = []                 # (t, texto) de perturbaciones
        self.hist = {c: [] for c in ("t", "B", "R", "Rr", "Rv", "C", "r", "e", "rebuf", "arranque")}
        self._prox_muestra = 0.0
        self._t_rep = 0.0
        self._suma_R = 0.0
        self._suma_C = 0.0
        self.C = self.capacidad()
        self._evento("Inicio de la reproducción (buffer vacío)")
        self._iniciar_descarga(0)

    def _generar_vbr(self):
        """Factor de tamaño de cada chunk respecto del promedio (complejidad de escena)."""
        desviacion_estandar = 0.30 * math.sqrt(1 - 0.85 ** 2)
        e = self.rng.normal(0, desviacion_estandar, N_CHUNKS)
        # Filtro AR(1): x[n] = e[n] + 0,85·x[n-1]. Da exactamente lo mismo que
        # scipy.signal.lfilter([1], [1, -0.85], e), sin tener que importar scipy.
        x = np.empty(N_CHUNKS)
        acum = 0.0
        for n, en in enumerate(e.tolist()):
            acum = en + 0.85 * acum
            x[n] = acum
        f = np.exp(x)
        f /= f.mean()
        return np.clip(f, 0.4, 2.2)

    # ----- señales ------------------------------------------------------------
    def capacidad(self):
        if self.t < self.fin_corte:
            return 0.0
        return self.p.capacidad_base * self.factor_caida * math.exp(self.ruido)

    def factor_chunk(self, k):
        k %= N_CHUNKS
        base = self.vbr_base[k] if self.p.vbr else 1.0
        return base * self.vbr_extra[k]

    def tasa_real(self):
        """Tasa real del chunk en descarga [kb/s]: tamaño real (con VBR) dividido por su duración."""
        return self.tam_actual / V

    def tam(self, i, k):
        """Tamaño del chunk k en la tasa i [kb]."""
        return V * TASAS[i] * self.factor_chunk(k)

    def _tams(self, i, k, n):
        idx = np.arange(k, k + n) % N_CHUNKS
        base = self.vbr_base[idx] if self.p.vbr else np.ones(n)
        return V * TASAS[i] * base * self.vbr_extra[idx]

    def r(self):
        """Entrada de referencia: reservorio efectivo [s]."""
        r = self.p.reservorio
        if self.p.reservorio_dinamico:
            r = max(r, self.r_dinamico)
        return min(r, BMAX - V - 20)

    def colchon(self):
        return max(20.0, min(self.p.colchon, BMAX - V - self.r()))

    def kp(self):
        return (RMAX - RMIN) / self.colchon()

    def error(self):
        return self.r() - self.B

    def mapa(self, B):
        """Mapa de chunks f(B) expresado como tasa [kb/s] (chunk promedio = V·f)."""
        r, c = self.r(), self.colchon()
        if B <= r:
            return RMIN
        if B >= r + c:
            return RMAX
        return RMIN + (RMAX - RMIN) * (B - r) / c

    def zona(self):
        if self.fase_arranque:
            return "Arranque"
        if self.B >= BMAX - V:
            return "Buffer lleno"
        r, c = self.r(), self.colchon()
        if self.B <= r:
            return "Reservorio"
        if self.B < r + c:
            return "Colchón"
        return "Reservorio superior"

    # ----- controlador ------------------------------------------------------
    def _actualizar_reservorio(self):
        """Reservorio dinámico: buffer necesario para seguir a Rmin con chunks VBR (solo crece)."""
        n = int(HORIZONTE_RES / V)
        descarga = self._tams(0, self.k, n) / RMIN          # segundos para bajar cada chunk a Rmin
        necesario = max(0.0, float(np.max(np.cumsum(descarga - V))))
        nuevo = min(RES_MAX, max(RES_MIN, necesario))
        if nuevo > self.r_dinamico + 0.5:
            self.r_dinamico = nuevo

    def _tam_ref(self, i):
        """Tamaño usado para decidir una SUBIDA: con lookahead, promedio de los próximos L chunks."""
        if not self.p.lookahead:
            return self.tam(i, self.k)
        L = int(min(LOOKAHEAD_MAX, max(1, self.B // V)))
        return float(self._tams(i, self.k, L).mean())

    def _decision_mapa(self):
        i, top = self.idx, len(TASAS) - 1
        if self.B <= self.r():
            return 0
        if self.B >= self.r() + self.colchon():
            return top                                   # reservorio superior: siempre Rmax
        f = V * self.mapa(self.B)                       # tamaño de chunk máximo sugerido [kb]
        if i < top and self._tam_ref(i + 1) <= f:       # barrera Rate+
            j = i + 1
            while j < top and self._tam_ref(j + 1) <= f:
                j += 1
            return j
        if i > 0 and f < self.tam(i - 1, self.k):       # barrera Rate-
            j = i - 1
            while j > 0 and f < self.tam(j, self.k):
                j -= 1
            return j
        return i

    def _decidir(self):
        i_mapa = self._decision_mapa()
        if not self.fase_arranque:
            return i_mapa
        # Fase de arranque (BBA-2): prealimentación con la velocidad del último chunk
        if self.ultimo_dB is not None and (self.ultimo_dB < 0 or i_mapa > self.idx):
            self.fase_arranque = False
            self._evento("Fin de la fase de arranque: decide el mapa")
            return i_mapa
        umbral = V * (0.875 - 0.375 * min(1.0, self.B / (self.r() + self.colchon())))
        if self.ultimo_dB is not None and self.ultimo_dB > umbral and self.idx < len(TASAS) - 1:
            return self.idx + 1
        return self.idx

    def _proxima_tasa(self):
        """Salida del controlador: (índice en la escalera, tasa en kb/s)."""
        if self.p.continuo:
            # Controlador proporcional ideal: la tasa sigue exactamente al mapa
            self.fase_arranque = False
            R = self.mapa(self.B)
            return max(i for i, x in enumerate(TASAS) if x <= R + 1e-9), R
        i = self._decidir()
        return i, float(TASAS[i])

    # ----- actuador -----------------------------------------------------------
    def _iniciar_descarga(self, i, R=None):
        if R is None:
            R = float(TASAS[i])
        if i != self.idx:
            self.cambios_tasa += 1
            self.idx = i
        self.R = R
        if self.p.reservorio_dinamico:
            self._actualizar_reservorio()
        self.tam_actual = V * R * self.factor_chunk(self.k)
        self.restante = self.tam_actual
        self.t_inicio = self.t
        self.descargando = True
        self.esperando_lugar = False

    def _chunk_completo(self):
        t_desc = max(self.t - self.t_inicio, DT)
        self.B += V
        self.cola.append([self.R, V])
        self.ultimo_dB = V - t_desc                     # ΔB del paper
        self.ultima_c = self.tam_actual / t_desc        # throughput medido [kb/s]
        self.k += 1
        self.descargando = False
        if not self.reproduciendo and self.B >= V:
            if self.en_rebuffer:
                self._evento("Se reanuda la reproducción")
            self.reproduciendo = True
            self.en_rebuffer = False
        if self.B <= BMAX - V:
            self._iniciar_descarga(*self._proxima_tasa())
        else:
            self.esperando_lugar = True

    # ----- proceso: un paso de integración ---------------------------------
    def paso(self):
        self.ruido += -self.ruido / THETA_RUIDO * DT + self.p.variabilidad * K_RUIDO * self.rng.normal()
        self.C = self.capacidad()

        if self.descargando:
            self.restante -= self.C * DT
            if self.restante <= 0:
                self._chunk_completo()
        elif self.esperando_lugar and self.B <= BMAX - V:
            self._iniciar_descarga(*self._proxima_tasa())

        if self.reproduciendo:
            self.B -= DT
            resto = DT
            while resto > 1e-12 and self.cola:
                usado = min(resto, self.cola[0][1])
                self.R_vista = self.cola[0][0]
                self.cola[0][1] -= usado
                resto -= usado
                if self.cola[0][1] <= 1e-9:
                    self.cola.popleft()
            self._t_rep += DT
            self._suma_R += self.R_vista * DT
            if self.B <= 0:
                self.B = 0.0
                self.reproduciendo = False
                self.en_rebuffer = True
                self.rebuffers += 1
                self._evento("REBUFFER: el video se congeló")
        self._suma_C += self.C * DT
        self.t += DT

        if self.t >= self._prox_muestra:
            self._registrar()
            self._prox_muestra += MUESTREO

    def avanzar(self, segundos):
        for _ in range(max(1, int(round(segundos / DT)))):
            self.paso()

    def _registrar(self):
        h = self.hist
        h["t"].append(self.t)
        h["B"].append(self.B)
        h["R"].append(self.R)
        h["Rr"].append(self.tasa_real() if self.descargando else np.nan)
        h["Rv"].append(self.R_vista if self.reproduciendo else np.nan)
        h["C"].append(self.C)
        h["r"].append(self.r())
        h["e"].append(self.error())
        h["rebuf"].append(self.en_rebuffer)
        h["arranque"].append(self.fase_arranque)

    def _evento(self, texto):
        m, s = divmod(int(self.t), 60)
        self.eventos.append(f"{m:02d}:{s:02d}  {texto}")

    # ----- perturbaciones -------------------------------------------------
    def corte_de_red(self, duracion=25.0):
        self.fin_corte = self.t + duracion
        self.marcas.append((self.t, "corte"))
        self._evento(f"PERTURBACIÓN: corte de red de {duracion:.0f} s")

    def alternar_caida(self, factor=0.6):
        if self.factor_caida == 1.0:
            self.factor_caida = factor
            self.marcas.append((self.t, "caída"))
            self._evento(f"PERTURBACIÓN: capacidad al {factor:.0%}")
        else:
            self.factor_caida = 1.0
            self.marcas.append((self.t, "fin caída"))
            self._evento("Capacidad restablecida")

    def rafaga_vbr(self, n=15, factor=1.8):
        idx = np.arange(self.k, self.k + n) % N_CHUNKS
        self.vbr_extra[idx] *= factor
        self.marcas.append((self.t, "VBR"))
        self._evento(f"PERTURBACIÓN: {n} chunks {factor}x más pesados")

    def seek(self):
        self.B = 0.0
        self.cola.clear()
        self.reproduciendo = False
        self.en_rebuffer = False
        self.fase_arranque = self.p.arranque
        self.ultimo_dB = None
        self.marcas.append((self.t, "seek"))
        self._evento("PERTURBACIÓN: seek, se vacía el buffer")
        self._iniciar_descarga(0)

    # ----- métricas ---------------------------------------------------------
    def tasa_promedio(self):
        """Tasa promedio que efectivamente vio el usuario."""
        return self._suma_R / self._t_rep if self._t_rep > 0 else 0.0

    def capacidad_promedio(self):
        return self._suma_C / self.t if self.t > 0 else 0.0

    def guardar_csv(self, archivo):
        h = self.hist
        with open(archivo, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "buffer_s", "tasa_pedida_kbps", "tasa_real_chunk_kbps", "tasa_reproducida_kbps", "capacidad_kbps",
                        "reservorio_s", "error_s", "rebuffer", "fase_arranque"])
            for f_ in zip(*(h[c] for c in ("t", "B", "R", "Rr", "Rv", "C", "r", "e", "rebuf", "arranque"))):
                w.writerow([f"{f_[0]:.1f}", f"{f_[1]:.2f}", f"{f_[2]:.0f}", "" if np.isnan(f_[3]) else f"{f_[3]:.0f}",
                            "" if np.isnan(f_[4]) else f"{f_[4]:.0f}",
                            f"{f_[5]:.0f}", f"{f_[6]:.1f}", f"{f_[7]:.2f}", int(f_[8]), int(f_[9])])


# ---------------------------------------------------------------------------
# Tablero de control interactivo
# ---------------------------------------------------------------------------
class Tablero:
    COL_B, COL_R, COL_C, COL_REF, COL_E = "#1f6fd1", "#d1621f", "#7a7a7a", "#2e9e5b", "#8a3fc2"
    COL_RR = "#e8a87c"
    INTERVALO_MS = 50            # período de refresco del tablero
    CUADROS_POR_PANEL = 4        # el panel de texto se actualiza 1 de cada 4 cuadros (5 veces por segundo)
    ATRASO_MAX = 0.25            # tope de tiempo real que se recupera en un cuadro [s]
    PASO_TASAS = 500.0           # el tope del eje de tasas se redondea a múltiplos de esto [kb/s]

    def __init__(self, params):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, Slider

        self.plt = plt
        self.sim = SimuladorBBA(params)
        self.pausado = False

        self.fig = plt.figure(figsize=(15, 9))
        try:
            self.fig.canvas.manager.set_window_title("Simulación BBA - Tablero de control")
        except Exception:
            pass
        self.fig.suptitle("Control adaptativo de tasa de video (BBA) - tablero de control",
                          fontsize=13, fontweight="bold", x=0.36, y=0.985)

        # --- gráficos -----------------------------------------------------
        self.ax_b = self.fig.add_axes([0.06, 0.67, 0.60, 0.28])
        self.ax_r = self.fig.add_axes([0.06, 0.445, 0.60, 0.19], sharex=self.ax_b)
        self.ax_e = self.fig.add_axes([0.06, 0.285, 0.60, 0.13], sharex=self.ax_b)

        ax = self.ax_b
        (self.l_B,) = ax.plot([], [], color=self.COL_B, lw=1.8, label="Buffer B(t)")
        (self.l_r,) = ax.plot([], [], color=self.COL_REF, lw=1.4, ls="--", label="Reservorio r")
        (self.l_rc,) = ax.plot([], [], color=self.COL_REF, lw=1, ls=":", label="Fin del colchón")
        (self.l_reb,) = ax.plot([], [], "x", color="red", ms=6, label="Rebuffer")
        ax.axhline(BMAX, color="#444", lw=0.8)
        ax.text(0.995, BMAX - 12, "Bmax = 240 s", transform=ax.get_yaxis_transform(), fontsize=8,
                color="#444", ha="right")
        ax.set_ylim(-8, BMAX + 15)
        ax.set_ylabel("Buffer [s]")
        ax.legend(loc="upper left", fontsize=8, ncol=4)
        ax.grid(alpha=0.3)

        ax = self.ax_r
        (self.l_C,) = ax.plot([], [], color=self.COL_C, lw=1, alpha=0.8, label="Capacidad C(t)")
        (self.l_Rr,) = ax.plot([], [], color=self.COL_RR, lw=1.1, drawstyle="steps-post",
                               label="Tasa real del chunk (VBR)")
        (self.l_R,) = ax.plot([], [], color=self.COL_R, lw=1.8, drawstyle="steps-post", label="Tasa pedida R(t)")
        (self.l_Rv,) = ax.plot([], [], color="#111", lw=1, ls=":", drawstyle="steps-post",
                               label="Tasa que ve el usuario")
        for tasa in TASAS:
            ax.axhline(tasa, color="#ccc", lw=0.6, zorder=0)
        ax.set_ylabel("kb/s")
        ax.legend(loc="upper left", fontsize=8, ncol=4)
        ax.grid(alpha=0.2)

        ax = self.ax_e
        (self.l_e,) = ax.plot([], [], color=self.COL_E, lw=1.4, label="Error e = r - B")
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_ylim(-BMAX, RES_MAX + 20)
        ax.set_ylabel("Error [s]")
        ax.set_xlabel("Tiempo de simulación [s]")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        for a in (self.ax_b, self.ax_r):
            a.tick_params(labelbottom=False)
        self.lineas_marcas = []
        self.marcas_dibujadas = 0

        # --- panel de indicadores ----------------------------------------------
        self.ax_txt = self.fig.add_axes([0.69, 0.285, 0.30, 0.67])
        self.ax_txt.axis("off")
        self.txt = self.ax_txt.text(0, 1, "", va="top", ha="left", family="monospace", fontsize=9)

        # --- blitting -----------------------------------------------------
        # Lo único que cambia cuadro a cuadro son las curvas, las marcas de perturbación
        # y el panel de texto. Se marcan como "animados": el resto de la figura (ejes,
        # grilla, leyendas, sliders, botones) se dibuja una sola vez, se guarda como fondo
        # y en cada cuadro solo se redibujan estos elementos encima.
        self._curvas = [self.l_B, self.l_r, self.l_rc, self.l_reb, self.l_C, self.l_Rr, self.l_R, self.l_Rv, self.l_e]
        self._leyendas = [a.get_legend() for a in (self.ax_b, self.ax_r, self.ax_e)]
        for artista in (*self._curvas, self.txt):
            artista.set_animated(True)
        self._fondo = None       # fondos guardados: {"graficos", "panel", "leyendas"}
        self._zonas = None       # rectángulos de la figura que se refrescan por blitting
        self._vista = None       # (límite derecho del eje t, tope del eje de tasas)
        self._cuadro = 0
        self.fig.canvas.mpl_connect("draw_event", self._al_dibujar)

        # --- sliders ------------------------------------------------------
        def slider(y, etiqueta, vmin, vmax, vinit, paso=None, fmt="%.0f"):
            a = self.fig.add_axes([0.16, y, 0.25, 0.022])
            return Slider(a, etiqueta, vmin, vmax, valinit=vinit, valstep=paso, valfmt=fmt)

        p = self.sim.p
        self.s_cap = slider(0.200, "Capacidad base [kb/s]", 100, 6000, p.capacidad_base, 50)
        self.s_var = slider(0.165, "Variabilidad de red [%]", 0, 60, p.variabilidad * 100, 1)
        self.s_res = slider(0.130, "Reservorio mínimo r [s]", RES_MIN, RES_MAX, p.reservorio, 1)
        self.s_col = slider(0.095, "Colchón [s] (define Kp)", 40, 180, p.colchon, 1)
        self.s_vel = slider(0.060, "Velocidad [x tiempo real]", 1, 50, p.velocidad, 1)
        self.s_cap.on_changed(lambda v: setattr(self.sim.p, "capacidad_base", float(v)))
        self.s_var.on_changed(lambda v: setattr(self.sim.p, "variabilidad", float(v) / 100))
        self.s_res.on_changed(self._cambio_reservorio)
        self.s_col.on_changed(lambda v: setattr(self.sim.p, "colchon", float(v)))
        self.s_vel.on_changed(lambda v: setattr(self.sim.p, "velocidad", float(v)))

        # --- casillas -------------------------------------------------------
        a = self.fig.add_axes([0.45, 0.02, 0.19, 0.21])
        a.set_title("Mecanismos del controlador", fontsize=9)
        self.etiquetas = ["Lógica de arranque", "Lookahead", "Reservorio dinámico", "Chunks VBR",
                          "Tasa continua (ideal)"]
        self.chk = CheckButtons(a, self.etiquetas,
                                [p.arranque, p.lookahead, p.reservorio_dinamico, p.vbr, p.continuo])
        self.chk.on_clicked(self._cambio_casilla)

        # --- botones ------------------------------------------------------
        def boton(x, y, texto, accion, color="#e8e8e8"):
            a = self.fig.add_axes([x, y, 0.155, 0.042])
            b = Button(a, texto, color=color, hovercolor="#cfcfcf")
            b.label.set_fontsize(9)
            b.on_clicked(accion)
            return b

        self.b_pausa = boton(0.665, 0.185, "Pausa", self._pausa, "#cfe3ff")
        self.b_reset = boton(0.665, 0.130, "Reiniciar", self._reiniciar)
        self.b_guardar = boton(0.665, 0.075, "Guardar PNG + CSV", self._guardar)
        self.b_corte = boton(0.830, 0.185, "Corte de red 25 s", lambda e: self.sim.corte_de_red(), "#ffe1cc")
        self.b_caida = boton(0.830, 0.130, "Caída de capacidad 60%", self._caida, "#ffe1cc")
        self.b_vbr = boton(0.830, 0.075, "Ráfaga de chunks VBR", lambda e: self.sim.rafaga_vbr(), "#ffe1cc")
        self.b_seek = boton(0.830, 0.020, "Seek (vaciar buffer)", lambda e: self.sim.seek(), "#ffe1cc")
        self.fig.text(0.665, 0.032, "Perturbaciones: columna derecha", fontsize=8, color="#666")

        # --- reloj del tablero --------------------------------------------
        self._t_prev = time.perf_counter()
        self._deuda = 0.0        # tiempo simulado pendiente de integrar [s]
        self._timer = self.fig.canvas.new_timer(interval=self.INTERVALO_MS)
        self._timer.add_callback(self._actualizar)
        self._timer.start()
        self.fig.canvas.mpl_connect("close_event", lambda e: self._timer.stop())

    # --- callbacks ----------------------------------------------------------
    def _cambio_reservorio(self, v):
        self.sim.p.reservorio = float(v)
        self.sim.r_dinamico = 0.0      # el reservorio dinámico se recalcula desde el nuevo mínimo

    def _cambio_casilla(self, etiqueta):
        campo = {"Lógica de arranque": "arranque", "Lookahead": "lookahead",
                 "Reservorio dinámico": "reservorio_dinamico", "Chunks VBR": "vbr",
                 "Tasa continua (ideal)": "continuo"}[etiqueta]
        valor = not getattr(self.sim.p, campo)
        setattr(self.sim.p, campo, valor)
        if campo == "arranque" and not valor:
            self.sim.fase_arranque = False
        if campo == "reservorio_dinamico" and not valor:
            self.sim.r_dinamico = 0.0

    def _pausa(self, _):
        self.pausado = not self.pausado
        self.b_pausa.label.set_text("Continuar" if self.pausado else "Pausa")

    def _reiniciar(self, _):
        self.sim.reiniciar()
        for l in self.lineas_marcas:
            l.remove()
        self.lineas_marcas = []
        self.marcas_dibujadas = 0
        self._deuda = 0.0

    def _caida(self, _):
        self.sim.alternar_caida()
        activa = self.sim.factor_caida < 1
        self.b_caida.label.set_text("Restablecer capacidad" if activa else "Caída de capacidad 60%")

    def _guardar(self, _):
        sello = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.fig.savefig(f"tablero_{sello}.png", dpi=150)
        self.sim.guardar_csv(f"simulacion_{sello}.csv")
        self.sim._evento(f"Guardado tablero_{sello}.png y .csv")
        self._fondo = None             # savefig cambió el tamaño del lienzo: rehacer el fondo

    # --- refresco ---------------------------------------------------------------
    def _avanzar_simulacion(self):
        """Avanza la simulación según el tiempo real transcurrido desde el cuadro anterior.

        Así la velocidad elegida se cumple aunque un cuadro tarde más de INTERVALO_MS en dibujarse.
        """
        ahora = time.perf_counter()
        transcurrido = min(ahora - self._t_prev, self.ATRASO_MAX)
        self._t_prev = ahora
        if self.pausado:
            return
        self._deuda += self.sim.p.velocidad * transcurrido
        pasos = int(self._deuda / DT)
        self._deuda -= pasos * DT
        for _ in range(pasos):
            self.sim.paso()

    def _actualizar(self, *_):
        self._avanzar_simulacion()
        self._actualizar_curvas()
        self._cuadro += 1
        lienzo = self.fig.canvas
        if self._fondo is None:
            self._panel()
            lienzo.draw_idle()         # redibujo completo; _al_dibujar guarda los fondos nuevos
            return
        self._dibujar_graficos()
        lienzo.blit(self._zonas["graficos"])
        if self._cuadro % self.CUADROS_POR_PANEL == 0:
            self._panel()
            self._dibujar_panel()
            lienzo.blit(self._zonas["panel"])

    def _al_dibujar(self, _evento):
        """Tras cada redibujo completo (inicio, resize, widgets) guarda los fondos y repone lo animado."""
        from matplotlib.transforms import Bbox

        lienzo = self.fig.canvas
        if lienzo.is_saving():         # savefig ya incluye los elementos animados
            return
        graficos = Bbox.union([a.bbox for a in (self.ax_b, self.ax_r, self.ax_e)])
        panel = Bbox.from_extents(0.68, 0.24, 1.0, 1.0).transformed(self.fig.transFigure)
        self._zonas = {"graficos": graficos, "panel": panel}
        self._fondo = {
            "graficos": lienzo.copy_from_bbox(graficos),
            "panel": lienzo.copy_from_bbox(panel),
            # Recorte de cada leyenda: se repone encima de las curvas, que es mucho más
            # barato que volver a dibujar la leyenda (y la mantiene por delante de ellas).
            "leyendas": [lienzo.copy_from_bbox(l.get_window_extent().padded(2)) for l in self._leyendas],
        }
        self._dibujar_graficos()
        self._dibujar_panel()

    def _dibujar_graficos(self):
        lienzo = self.fig.canvas
        lienzo.restore_region(self._fondo["graficos"])
        for artista in (*self._curvas, *self.lineas_marcas):
            self.fig.draw_artist(artista)
        for recorte in self._fondo["leyendas"]:
            lienzo.restore_region(recorte)

    def _dibujar_panel(self):
        self.fig.canvas.restore_region(self._fondo["panel"])
        self.fig.draw_artist(self.txt)

    def _actualizar_curvas(self):
        s = self.sim
        n = int(VENTANA / MUESTREO) + 2
        h = {c: np.asarray(s.hist[c][-n:]) for c in ("t", "B", "R", "Rr", "Rv", "C", "r", "e", "rebuf")}
        t = h["t"]
        if len(t) == 0:
            return
        self.l_B.set_data(t, h["B"])
        self.l_r.set_data(t, h["r"])
        rc = np.minimum(h["r"] + s.colchon(), BMAX)
        self.l_rc.set_data(t, rc)
        reb = h["rebuf"].astype(bool)
        self.l_reb.set_data(t[reb], np.zeros(reb.sum()))
        self.l_Rr.set_data(t, h["Rr"])
        self.l_R.set_data(t, h["R"])
        self.l_Rv.set_data(t, h["Rv"])
        self.l_C.set_data(t, h["C"])
        self.l_e.set_data(t, h["e"])

        # Los límites de los ejes forman parte del fondo: se mueven de a escalones para no
        # obligar a redibujar toda la figura en cada cuadro. La ventana de tiempo salta, a lo
        # sumo, una vez por segundo real.
        salto = max(10.0, s.p.velocidad)
        t1 = max(VENTANA, math.ceil(s.t / salto) * salto)
        pico = max(float(h["C"].max()), float(np.nanmax(h["Rr"])) if np.isfinite(h["Rr"]).any() else 0.0)
        tope = max(RMAX * 1.12, math.ceil(pico * 1.08 / self.PASO_TASAS) * self.PASO_TASAS)
        if (t1, tope) != self._vista:
            self._vista = (t1, tope)
            self.ax_b.set_xlim(t1 - VENTANA, t1)
            self.ax_r.set_ylim(0, tope)
            self._fondo = None

        while self.marcas_dibujadas < len(s.marcas):
            tm, etiqueta = s.marcas[self.marcas_dibujadas]
            for a in (self.ax_b, self.ax_r, self.ax_e):
                self.lineas_marcas.append(a.axvline(tm, color="#d1621f", ls="--", lw=1, animated=True))
            self.lineas_marcas.append(self.ax_b.text(tm + 2, BMAX - 30, etiqueta, fontsize=8, color="#d1621f",
                                                     clip_on=True, animated=True))
            self.marcas_dibujadas += 1

    def _panel(self):
        s = self.sim
        m, seg = divmod(int(s.t), 60)
        if s.en_rebuffer:
            estado = "REBUFFER (congelado)"
        elif not s.reproduciendo:
            estado = "Cargando"
        else:
            estado = "Reproduciendo"
        if self.pausado:
            estado = "PAUSA - " + estado
        kp = s.kp()
        tau = s.C / kp if kp > 0 else float("nan")
        c_med = f"{s.ultima_c:7.0f}" if s.ultima_c else "      -"
        lineas = [
            "INDICADORES DEL LAZO",
            "-" * 38,
            f"Tiempo simulado      {m:02d}:{seg:02d}",
            f"Estado               {estado}",
            f"Zona del mapa        {s.zona()}",
            "",
            f"Buffer B             {s.B:7.1f} s",
            f"Referencia r         {s.r():7.1f} s",
            f"Error e = r - B      {s.error():7.1f} s",
            f"Colchón              {s.colchon():7.1f} s",
            "",
            f"Tasa pedida R        {s.R:7.0f} kb/s",
            f"Tasa real del chunk  {s.tasa_real():7.0f} kb/s",
            f"Factor VBR phi_k     {s.factor_chunk(s.k):7.2f}",
            f"Tasa que ve usuario  {s.R_vista:7.0f} kb/s",
            f"Capacidad real C     {s.C:7.0f} kb/s",
            f"Capacidad medida c[k]{c_med} kb/s",
            f"Mapa f(B)            {s.mapa(s.B):7.0f} kb/s",
            "",
            f"Kp                   {kp:7.1f} kb/s por s",
            f"tau = C/Kp           {tau:7.1f} s",
            "",
            f"Rebuffers            {s.rebuffers:7d}",
            f"Cambios de tasa      {s.cambios_tasa:7d}",
            f"Tasa promedio vista  {s.tasa_promedio():7.0f} kb/s",
            f"Capacidad promedio   {s.capacidad_promedio():7.0f} kb/s",
            "",
            "REGISTRO DE EVENTOS",
            "-" * 38,
            *s.eventos,
        ]
        self.txt.set_text("\n".join(lineas))
        self.txt.set_color("#b00000" if s.en_rebuffer else "black")

    def mostrar(self):
        self.plt.show()


# ---------------------------------------------------------------------------
# Escenarios sin ventana (para verificar el modelo y armar gráficos del informe)
# ---------------------------------------------------------------------------
def correr(params, duracion, eventos=()):
    """eventos: lista de (t, función(sim))."""
    sim = SimuladorBBA(params)
    pendientes = sorted(eventos, key=lambda e: e[0])
    while sim.t < duracion:
        while pendientes and sim.t >= pendientes[0][0]:
            pendientes.pop(0)[1](sim)
        sim.paso()
    return sim


def graficar(sims, titulo, archivo, nombres=None):
    import matplotlib.pyplot as plt

    fig, (ax_b, ax_r, ax_e) = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True,
                                           gridspec_kw={"height_ratios": [3, 2, 1.4]})
    estilos = ["-", "--", ":"]
    for j, sim in enumerate(sims):
        h = {c: np.asarray(v) for c, v in sim.hist.items()}
        sufijo = f" ({nombres[j]})" if nombres else ""
        ls = estilos[j % 3]
        ax_b.plot(h["t"], h["B"], ls, color=Tablero.COL_B, lw=1.6, label="Buffer B" + sufijo)
        ax_r.plot(h["t"], h["R"], ls, color=Tablero.COL_R, lw=1.6, drawstyle="steps-post", label="Tasa pedida R" + sufijo)
        ax_r.plot(h["t"], h["Rv"], ls, color="#111", lw=0.9, drawstyle="steps-post", alpha=0.7,
                  label="Tasa vista" + sufijo)
        ax_e.plot(h["t"], h["e"], ls, color=Tablero.COL_E, lw=1.3, label="e = r - B" + sufijo)
        if j == 0:
            ax_b.plot(h["t"], h["r"], color=Tablero.COL_REF, ls="--", lw=1.2, label="Reservorio r")
            ax_r.plot(h["t"], h["C"], color=Tablero.COL_C, lw=1, alpha=0.8, label="Capacidad C")
            reb = h["rebuf"].astype(bool)
            if reb.any():
                ax_b.plot(h["t"][reb], np.zeros(reb.sum()), "x", color="red", ms=5, label="Rebuffer")
            for tm, etiqueta in sim.marcas:
                for a in (ax_b, ax_r, ax_e):
                    a.axvline(tm, color="#d1621f", ls="--", lw=1)
                ax_b.text(tm + 3, BMAX - 25, etiqueta, color="#d1621f", fontsize=9)
    ax_b.axhline(BMAX, color="#444", lw=0.8)
    ax_b.set_ylim(-8, BMAX + 15)
    ax_b.set_ylabel("Buffer [s]")
    ax_r.set_ylabel("kb/s")
    ax_e.set_ylabel("Error [s]")
    ax_e.axhline(0, color="#444", lw=0.8)
    ax_e.set_xlabel("Tiempo [s]")
    for a in (ax_b, ax_r, ax_e):
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8, ncol=2)
    fig.suptitle(titulo, fontweight="bold")
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def tiempo_hasta(sim, desde, fraccion, final):
    """Primer instante (desde 'desde') en que B alcanza 'fraccion' del cambio hacia 'final'."""
    t = np.asarray(sim.hist["t"])
    B = np.asarray(sim.hist["B"])
    m = t >= desde
    b0 = B[m][0]
    objetivo = b0 + fraccion * (final - b0)
    sube = final > b0
    ok = (B[m] >= objetivo) if sube else (B[m] <= objetivo)
    return float(t[m][ok][0] - desde) if ok.any() else float("nan")


def escenario(nombre):
    ideal = Parametros(variabilidad=0.0, vbr=False, reservorio_dinamico=False, reservorio=90.0, colchon=126.0)
    kp = (RMAX - RMIN) / 126.0
    print(f"\n=== Escenario: {nombre} ===")

    if nombre == "arranque":
        a = correr(replace(ideal, arranque=False), 900)
        b = correr(replace(ideal, arranque=True), 900)
        for etiqueta, s in (("sin lógica de arranque", a), ("con lógica de arranque", b)):
            h = s.hist
            t, R, Rv = np.asarray(h["t"]), np.asarray(h["R"]), np.asarray(h["Rv"])
            llega = t[R >= 1750]
            ve = t[Rv >= 1750]
            print(f"  {etiqueta}: tasa VISTA media primeros 60 s = {np.nanmean(Rv[t <= 60]):.0f} kb/s, "
                  f"120 s = {np.nanmean(Rv[t <= 120]):.0f}, 300 s = {np.nanmean(Rv[t <= 300]):.0f} | "
                  f"pide 1750 en t = {llega[0]:.0f} s, el usuario la ve en t = {ve[0]:.0f} s | "
                  f"B final = {h['B'][-1]:.1f} s | rebuffers = {s.rebuffers}")
        bf = a.hist["B"][-1]
        print(f"  B de equilibrio teórico = r + (C - Rmin)/Kp = {90 + (1750 - 235) / kp:.1f} s")
        print(f"  Sin arranque: 63 % del buffer final en {tiempo_hasta(a, 0, 0.632, bf):.0f} s, "
              f"98 % en {tiempo_hasta(a, 0, 0.98, bf):.0f} s (tau teórico lineal = {1750 / kp:.0f} s)")
        graficar([a, b], "Arranque con capacidad constante de 1750 kb/s",
                 "escenario_arranque.png", ["sin arranque", "con arranque"])

    elif nombre == "caida":
        print(f"  Capacidad 1750 -> 1050 kb/s en t = 700 s | tau lineal = C0/Kp = {1050 / kp:.0f} s")
        sims = []
        for etiqueta, cont in (("escalera real", False), ("tasa continua", True)):
            s = correr(replace(ideal, continuo=cont), 1400, [(700, lambda x: x.alternar_caida(0.6))])
            sims.append(s)
            h = s.hist
            t, B = np.asarray(h["t"]), np.asarray(h["B"])
            b_antes = B[(t > 650) & (t < 700)].mean()
            b_desp = B[t > 1300].mean()
            print(f"  {etiqueta}: buffer {b_antes:.1f} -> {b_desp:.1f} s, caída = {b_antes - b_desp:.1f} s "
                  f"(teórico ΔC/Kp = {700 / kp:.1f} s) | 63 % del cambio en "
                  f"{tiempo_hasta(s, 700, 0.632, b_desp):.0f} s, 98 % en {tiempo_hasta(s, 700, 0.98, b_desp):.0f} s"
                  f" | tasa final = {h['R'][-1]:.0f} kb/s | rebuffers = {s.rebuffers}")
        graficar(sims, "Caída escalonada de capacidad: 1750 -> 1050 kb/s",
                 "escenario_caida.png", ["escalera real", "tasa continua"])

    elif nombre == "corte":
        p = replace(ideal, variabilidad=0.10, vbr=True, reservorio_dinamico=True, reservorio=30)
        s = correr(p, 1200, [(600, lambda x: x.corte_de_red(25))])
        h = s.hist
        t, B = np.asarray(h["t"]), np.asarray(h["B"])
        print(f"  Buffer al empezar el corte = {B[t >= 600][0]:.1f} s, "
              f"mínimo durante el corte = {B[(t >= 600) & (t <= 640)].min():.1f} s, rebuffers = {s.rebuffers}")
        graficar([s], "Corte de red de 25 s (t = 600 s)", "escenario_corte.png")

    elif nombre == "saturacion":
        p = replace(ideal, capacidad_base=200)
        s = correr(p, 600)
        print(f"  Capacidad 200 kb/s < Rmin = {RMIN} kb/s -> rebuffers = {s.rebuffers}, "
              f"tasa final = {s.hist['R'][-1]} kb/s")
        graficar([s], "Saturación: capacidad por debajo de Rmin", "escenario_saturacion.png")

    elif nombre == "vbr":
        p = Parametros(variabilidad=0.20, capacidad_base=2000)
        a = correr(replace(p, lookahead=False), 1800)
        b = correr(replace(p, lookahead=True), 1800)
        for etiqueta, s in (("sin lookahead", a), ("con lookahead", b)):
            print(f"  {etiqueta}: cambios de tasa = {s.cambios_tasa}, rebuffers = {s.rebuffers}, "
                  f"tasa promedio = {s.tasa_promedio():.0f} kb/s, reservorio final = {s.r():.0f} s")
        graficar([a, b], "Chunks VBR y red variable: efecto del lookahead",
                 "escenario_vbr.png", ["sin lookahead", "con lookahead"])


def main():
    ap = argparse.ArgumentParser(description="Simulación del control ABR basado en buffer (BBA)")
    ap.add_argument("--escenario", choices=["arranque", "caida", "corte", "saturacion", "vbr", "todos"],
                    help="corre un escenario sin ventana y guarda un PNG")
    args = ap.parse_args()
    if args.escenario:
        import matplotlib
        matplotlib.use("Agg")
        lista = ["arranque", "caida", "corte", "saturacion", "vbr"] if args.escenario == "todos" else [args.escenario]
        for n in lista:
            escenario(n)
    else:
        Tablero(Parametros()).mostrar()


if __name__ == "__main__":
    main()
