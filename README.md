# Obligations assimilables du Trésor (OAT) disponibles en DEGIRO

Aplicación en Python (**Streamlit** + **Plotly**) para analizar y comparar las **25 emisiones de OAT francesas** de [listado_de_oat_disponibles_en_degiro.md](listado_de_oat_disponibles_en_degiro.md), con cotizaciones y **volumen medio diario de las últimas 5 sesiones** desde **Euronext París (`XPAR`)**.

## Estructura del Proyecto

```text
bonds/
├── app.py                                 # Interfaz Streamlit principal
├── listado_de_oat_disponibles_en_degiro.md # Catálogo de 25 OATs disponibles en DEGIRO
├── requirements.txt                       # Dependencias Python
├── core/
│   ├── oat_catalog.py                     # Parser del catálogo MD + mapa de ISINs
│   ├── market_data.py                     # Cliente Euronext París (cotización + CSV 5d)
│   ├── oat_analyzer.py                    # Analítica del universo OAT y ajuste de curva
│   ├── bond_engine.py                     # Motor matemático (YTM, duración, convexidad)
│   ├── day_count.py                       # Convenciones de conteo de días (ACT/ACT, 30/360, ACT/365)
│   └── models.py                          # Modelos Pydantic v2 y dataclasses
├── ui/
│   ├── oat_charts.py                      # Gráfico interactivo YTM vs. Duración Modificada
│   └── oat_screener.py                    # Filtros (deslizadores + checkboxes) y tabla CSV
└── tests/
    ├── test_bond_engine.py                # Tests del motor matemático
    └── test_oat_universe.py               # Tests del catálogo, market data y universo OAT
```

## Ejecución

```bash
pip install -r requirements.txt
pytest -v
streamlit run app.py
```
