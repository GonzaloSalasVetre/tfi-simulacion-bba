# Simulación del control de tasa de video basado en el buffer (BBA)

Trabajo Final Integrador de **Teoría de Control**, Tecnologías de la Automatización (K4521), UTN FRBA, 2.º cuatrimestre de 2026.

- **Alumno:** Gonzalo Salas Vetre
- **Profesor:** Omar O. Civale
- **Repositorio:** https://github.com/GonzaloSalasVetre/tfi-simulacion-bba

El programa simula en tiempo real el algoritmo de selección adaptativa de tasa basado en el buffer (BBA) que usa el reproductor web de Netflix. Implementa la versión final del algoritmo, BBA-Others (Huang et al., ACM SIGCOMM 2014), con todos sus mecanismos:

- mapa de fragmentos con reservorio, colchón y reservorio superior;
- barreras de cambio de tasa (histéresis);
- *lookahead*, que mira los fragmentos futuros antes de subir de tasa;
- reservorio dinámico;
- fase de arranque.

El tablero muestra la interacción entre la referencia, el error, la tasa elegida, la capacidad de la red y la ocupación del buffer, y permite aplicar perturbaciones mientras la simulación corre.

## Acceso al código

El repositorio es público y no necesita cuenta de GitHub. Hay dos formas de obtener el código:

**Opción 1: descargar un ZIP**

1. Entrar a https://github.com/GonzaloSalasVetre/tfi-simulacion-bba
2. Hacer clic en **Code** y después en **Download ZIP**.
3. Descomprimir el archivo.

**Opción 2: clonar con Git**

```bash
git clone https://github.com/GonzaloSalasVetre/tfi-simulacion-bba.git
cd tfi-simulacion-bba
```

## Recursos necesarios

| Recurso | Versión | Para qué |
|---|---|---|
| Python | 3.9 o superior | Ejecutar el programa |
| NumPy | cualquiera reciente | Cálculo numérico y generación de ruido |
| Matplotlib | 3.5 o superior | Gráficos y tablero interactivo |
| Tkinter | incluido con Python en Windows y macOS | Ventana del tablero (backend gráfico) |

No necesita conexión a Internet ni datos externos: la red y los tamaños de los fragmentos se generan dentro del programa.

### Instalación de dependencias

```bash
pip install -r requirements.txt
```

o directamente:

```bash
pip install numpy matplotlib
```

En Linux, si al abrir el tablero aparece un error de backend gráfico, instalar Tkinter:

```bash
sudo apt install python3-tk      # Debian / Ubuntu
```

## Uso

### Tablero interactivo en tiempo real

```bash
python simulacion_bba.py
```

Se abre una ventana con:

- **Gráficos** de los últimos 600 s de simulación:
  - buffer con reservorio y fin del colchón;
  - capacidad de la red, tasa pedida y tasa que ve el usuario;
  - error.
- **Panel de indicadores:**
  - estado de la reproducción y zona del mapa;
  - buffer, referencia, error y tasas;
  - capacidad real y medida;
  - ganancia del mapa y constante de tiempo;
  - cantidad de *rebuffers* y de cambios de tasa, y tasa media;
  - registro de eventos.
- **Controles deslizantes:**
  - capacidad base de la red;
  - variabilidad de la red;
  - reservorio mínimo;
  - largo del colchón (define la ganancia del controlador);
  - velocidad de simulación (de 1 a 50 veces el tiempo real).
- **Casillas** para activar o desactivar cada mecanismo del controlador: lógica de arranque, *lookahead*, reservorio dinámico, fragmentos de tamaño variable (VBR) y tasa continua (modelo lineal ideal).
- **Botones:**
  - Pausa / Continuar;
  - Reiniciar;
  - Guardar PNG + CSV, que guarda una imagen del tablero y el historial de la simulación en la carpeta desde donde se ejecutó el programa.
- **Botones de perturbación:**
  - corte de red de 25 s;
  - caída de capacidad al 60 %, que el mismo botón restablece;
  - ráfaga de 15 fragmentos 1,8 veces más pesados;
  - *seek* (vacía el buffer).

### Escenarios de verificación (sin ventana)

Corren casos predefinidos, imprimen los resultados en la consola y guardan un gráfico PNG por escenario:

```bash
python simulacion_bba.py --escenario todos
```

| Escenario | Qué verifica | Archivo generado |
|---|---|---|
| `arranque` | Transitorio desde buffer vacío, con y sin lógica de arranque | `escenario_arranque.png` |
| `caida` | Respuesta ante una caída escalonada de capacidad; compara con el modelo lineal | `escenario_caida.png` |
| `corte` | Corte de red de 25 s | `escenario_corte.png` |
| `saturacion` | Capacidad menor que la tasa mínima (pérdida de control) | `escenario_saturacion.png` |
| `vbr` | Efecto del *lookahead* con fragmentos de tamaño variable | `escenario_vbr.png` |

Para correr uno solo:

```bash
python simulacion_bba.py --escenario caida
```

## Estructura del repositorio

```
tfi-simulacion-bba/
├── simulacion_bba.py   # Programa completo: modelo, tablero y escenarios
├── requirements.txt    # Dependencias de Python
└── README.md           # Este archivo
```

Dentro de `simulacion_bba.py`:

- `SimuladorBBA`: modelo del lazo de control (controlador BBA, actuador, red y buffer).
- `Tablero`: interfaz gráfica en tiempo real.
- `escenario()`: casos de verificación sin ventana.

## Referencias

- Huang, T.-Y., Johari, R., McKeown, N., Trunnell, M. y Watson, M. (2014). *A Buffer-Based Approach to Rate Adaptation: Evidence from a Large Video Streaming Service*. ACM SIGCOMM 2014. DOI: 10.1145/2619239.2626296
