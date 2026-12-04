# Análisis Exploratorio de Plantas de Generación Eléctrica a Nivel Global

Aplicación interactiva desarrollada en **Streamlit** para explorar el conjunto de datos *Global Power Plant Database* como parte de la **Tarea 4** en la **Universidad Nacional Abierta y a Distancia (UNAD)**.

## Estructura del dashboard

* **Barra lateral (Filtros):** Permite filtrar por tipo de combustible principal (`fuel1`) y por rango de capacidad instalada (`capacity_mw`).
* **Pestaña 1 — Exploración de datos:** Muestra la tabla de registros filtrados y el resumen estadístico descriptivo de `capacity_mw` por tipo de combustible.
* **Pestaña 2 — Visualizaciones:** Incluye gráficas comparativas de proporción por cantidad de plantas y capacidad en MW, relación entre capacidad instalada y generación estimada, distribución de capacidad por combustible y una exploración opcional por año de entrada en operación (`commissioning_year`).
* **Pestaña 3 — Validación estadística:** Compara la capacidad promedio (`capacity_mw`) entre plantas de **Gas** y **Carbón** mediante prueba *t* de Welch para evaluar diferencias entre grupos en la muestra filtrada.
* **Pestaña 4 — Hallazgos:** Presenta la síntesis de resultados, interpretación general y recomendaciones.

## Fuente de datos

* *Global Power Plant Database* (`global_power_plant_database.csv`).

## Ejecución en local

1. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
