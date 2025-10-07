# UBA-AST1-tp2
# TP2 — Linear Predictive Coding (LPC) con Python (UBA AST1)

Este repositorio/notebook contiene una implementación **paso a paso** del pipeline LPC aplicado a voz: análisis por autocorrelación, filtro de predicción, estimación de excitación, respuestas en frecuencia, síntesis y evaluación.

---

## Requisitos

- Python 3.10+  
- Paquetes: `numpy`, `matplotlib`, `ipython` (para `Audio`), `librosa` *(opcional para espectrogramas; hay alternativas sin librosa)*  
- Jupyter (Notebook o Lab)

Instalación mínima:

```bash
pip install numpy matplotlib ipython jupyter
# opcional:
pip install librosa
```

---

## Descarga de datos y utilidades (celda bash inicial)

Pegá al **inicio** del notebook:

```bash
%%bash
set -euo pipefail

mkdir -p data tp2_tools

URL_WAV="https://raw.githubusercontent.com/ctalamilla/UBA-AST1-tp2/main/data/estocastico.wav"
URL_REC="https://raw.githubusercontent.com/ctalamilla/UBA-AST1-tp2/main/tp2_tools/recorte.py"

curl -L --fail -o data/estocastico.wav "$URL_WAV"
curl -L --fail -o tp2_tools/recorte.py "$URL_REC"

echo "Descargas OK:"
ls -lh data/estocastico.wav tp2_tools/recorte.py
```

Chequeo rápido:

```python
import sys, wave, os
sys.path.append("tp2_tools")
from recorte import recortar

assert os.path.exists("data/estocastico.wav")
with wave.open("data/estocastico.wav","rb") as wf:
    print("WAV:", wf.getnchannels(),"ch", wf.getframerate(),"Hz", wf.getnframes(),"frames")
print("recorte.py importado OK.")
```

---

## Estructura sugerida

```
.
├─ data/
│  └─ estocastico.wav
├─ tp2_tools/
│  └─ recorte.py
├─ TP2_LPC_template.ipynb   # notebook de trabajo (ejercicios 1–13+)
└─ README.md
```

---

## Flujo de trabajo (resumen por ejercicios)

1. **(Ej. 1) Carga y escucha del audio**  
   Cargar `data/estocastico.wav` y reproducirlo; obtener `senial` y `fs_hz`.

2. **(Ej. 2) Marcado de vocales (markers)**  
   Usar `recortar` de `tp2_tools/recorte.py` o definir manualmente una lista `markers = [(ini, fin), ...]` en **muestras**.  
   Se provee celda para plotear la señal y sombrear markers.

3. **(Ej. 3) LPC por autocorrelación (Yule–Walker)**  
   Implementación con `numpy.correlate` (autocorrelación sesgada) → Toeplitz \(R\), vector \(r\) → `np.linalg.solve` → \(h\).  
   **Orden recomendado**: 20.

4. **(Ej. 4) Filtro de predicción**  
   Respuesta impulsiva: `h_f = [1, -h1, -h2, ..., -hM]`.

5. **(Ej. 5) Excitación y f₀**  
   \(\hat{x} = y * h_f\) y f₀ por pico de autocorrelación en rango 60–400 Hz.

6. **(Ej. 6) |H_f|**  
   Magnitud del filtro de predicción (FIR). Valles en formantes.

7. **(Ej. 7) |H_i|**  
   Magnitud del filtro de **síntesis** (IIR all–pole). Picos en formantes (F1–F3). Se provee detector simple sin SciPy.

8. **(Ej. 8) Síntesis directa (ecuación en diferencias)**  
   \(\hat{y}[t] = \hat{x}[t] + \sum_{k=1}^M h_k \hat{y}[t-k]\).  
   Se incluye versión con estados para encadenar tramas.

9. **(Ej. 9) LPC por ventanas**  
   25 ms / hop 10 ms, Hamming, orden 20 → matriz \([n_\text{frames}\times 20]\).

10. **(Ej. 10) Espectrograma**  
    STFT coherente con 25 ms / 10 ms (con `librosa` o `matplotlib.specgram`).

11. **(Ej. 11) |H_f| y |H_i| de una vocal**  
    Elegir ventana central por marker; graficar y estimar F1–F3.  
    Versión masiva: procesa **todos** los `markers` y arma una tabla.

12. **(Ej. 12) Excitación por tramas + recomposición**  
    Para cada trama: LPC → \(h_f\) → \(\hat{x}_i\); recomponer con **overlap–add** y **compensación de ventana** (suma de \(w^2\)).

13. **(Ej. 13) Reconstrucción completa \(\hat{y}\)**  
    Síntesis IIR por tramas con \(h_i\) (del análisis) + OLA y compensación.  
    Se incluye **escucha** y **plots** (forma de onda y espectrograma).  
    Se guarda `y_hat_signal.wav`.

14–15. *(Opcionales del notebook plantilla)*  
    - **Reemplazo de vocales** por /e/ con \(h\) de referencia.  
    - **Duplicar f₀** en segmentos sonoros (regla TP).

---

## Snippets clave

**Cálculo LPC (Ej. 3):**
```python
import numpy as np

def autocorr_biased(y, maxlag):
    y = np.asarray(y, float); N = len(y)
    r_full = np.correlate(y, y, mode="full")
    mid = len(r_full)//2
    return r_full[mid:mid+maxlag+1] / N

def toeplitz_from_r(r, order):
    idx = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
    return r[idx]

def lpc_from_signal(y, order=20):
    y = np.asarray(y, float)
    r = autocorr_biased(y, order)
    R = toeplitz_from_r(r, order)
    r_vec = r[1:order+1]
    # regularización leve (opcional)
    eps = 1e-8 * (r[0] if r[0] > 0 else 1.0)
    R = R + eps*np.eye(order)
    return np.linalg.solve(R, r_vec)
```

**Filtro de predicción (Ej. 4):**
```python
def pred_filter_impulse_response(h):
    h = np.asarray(h, float).ravel()
    hf = np.empty(len(h)+1, float); hf[0] = 1.0; hf[1:] = -h
    return hf
```

**Síntesis por ecuación en diferencias (Ej. 8/13):**
```python
def synthesize_from_excitation(x_hat, h, zi=None):
    x_hat = np.asarray(x_hat, float).ravel()
    h = np.asarray(h, float).ravel(); M = len(h)
    y = np.zeros_like(x_hat); buf = np.zeros(M) if zi is None else np.array(zi, float)[:M]
    if buf.size < M: buf = np.pad(buf, (0, M-buf.size))
    for t in range(len(x_hat)):
        y[t] = x_hat[t] + (h @ buf if M>0 else 0.0)
        if M>0: buf[1:] = buf[:-1]; buf[0] = y[t]
    return y, buf
```

---

## Consejos y resolución de problemas

- **Orden LPC**: usar **20** (voz banda ancha, ~25 ms). Probá 16–24 si hay inestabilidad.  
- **Ventanas**: Hamming para análisis/síntesis; compensá al recomponer (suma de \(w^2\)).  
- **Regularización**: `R += eps*I` evita matrices mal condicionadas.  
- **Ganancia**: tras síntesis, un **ajuste LS** (`g = <ŷ,y>/<ŷ,ŷ>`) alinea escala con la referencia.  
- **SNR negativo**: medir en **zona central** de la trama y revisar ventaneo, regularización y ganancia.  
- **Librosa faltante**: usá `matplotlib.specgram` para espectrogramas.

---

## Créditos

- Audio y utilidades (recorte) tomados del repositorio de la cátedra UBA-AST1 TP2.  
- Este notebook implementa el enfoque clásico **LPC por autocorrelación/Yule–Walker**, con pipeline fuente–filtro y síntesis all–pole.

---

## Licencia

Uso académico. Ver condiciones del material original en el repositorio de la cátedra correspondiente.
