import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import streamlit as st

st.set_page_config(
    page_title="Dashboard EDA - Global Power Plant Database",
    layout="wide",
)


def clasificar_grupo(combustible):
    if combustible in ["Hydro", "Solar", "Wind", "Geothermal", "Wave and Tidal", "Biomass"]:
        return "Renovables"
    elif combustible in ["Coal", "Gas"]:
        return "Carbón y Gas"
    elif combustible == "Nuclear":
        return "Nuclear"
    return "Otras"


@st.cache_data
def cargar_datos():
    df = pd.read_csv("global_power_plant_database.csv")
    df = df.dropna(subset=["fuel1", "capacity_mw"]).copy()
    df["grupo"] = df["fuel1"].apply(clasificar_grupo)
    return df


datos = cargar_datos()

# Filtros en la barra lateral (categórico + numérico)
with st.sidebar:
    st.header("Filtros")
    opciones_fuel = sorted(datos["fuel1"].unique())
    sel_fuel = st.multiselect(
        "Tipo de combustible principal (fuel1)",
        options=opciones_fuel,
        default=opciones_fuel,
    )

    min_cap = float(datos["capacity_mw"].min())
    max_cap = float(datos["capacity_mw"].max())
    rango_cap = st.slider(
        "Capacidad instalada [MW]",
        min_value=min_cap,
        max_value=max_cap,
        value=(min_cap, max_cap),
    )

dff = datos[
    datos["fuel1"].isin(sel_fuel)
    & datos["capacity_mw"].between(rango_cap[0], rango_cap[1])
].copy()

if dff.empty:
    st.warning("No hay registros con los filtros seleccionados. Ajusta los filtros.")
    st.stop()

st.title("Análisis Exploratorio de Plantas de Generación Eléctrica a Nivel Global")
st.caption("Basado en Global Power Plant Database — Tarea 4 (UNAD)")

# Métricas clave sobre datos filtrados (dff)
c1, c2, c3 = st.columns(3)
c1.metric("Registros", f"{len(dff):,}")
c2.metric("Media capacidad [MW]", f"{dff['capacity_mw'].mean():.2f}")
c3.metric("Desviación estándar [MW]", f"{dff['capacity_mw'].std():.2f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "Exploración de datos",
    "Visualizaciones",
    "Validación estadística",
    "Hallazgos",
])

with tab1:
    st.subheader("Datos filtrados")
    cols_mostrar = [
        c
        for c in [
            "name",
            "country_long",
            "fuel1",
            "grupo",
            "capacity_mw",
            "commissioning_year",
            "estimated_generation_gwh",
            "estimated_generation_gwh_2017",
        ]
        if c in dff.columns
    ]
    st.dataframe(dff[cols_mostrar], width="stretch")

    st.subheader("Resumen por tipo de combustible (fuel1)")
    st.dataframe(dff.groupby("fuel1")["capacity_mw"].describe(), width="stretch")

with tab2:
    # 1. Gráfico de tortas comparativas
    st.subheader("1. Proporción por número de plantas vs. capacidad total [MW]")
    colores_grupo = {
        "Renovables": "#66b3ff",
        "Carbón y Gas": "#ff9999",
        "Nuclear": "#99ff99",
        "Otras": "#ffcc99",
    }
    fig_pie, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    conteo = dff["grupo"].value_counts()
    if not conteo.empty:
        conteo.plot(
            kind="pie",
            ax=ax1,
            autopct="%1.1f%%",
            startangle=140,
            colors=[colores_grupo.get(k, "#cccccc") for k in conteo.index],
            wedgeprops={"edgecolor": "white"},
        )
    ax1.set_title("Proporción por Número de Plantas")
    ax1.set_ylabel("")

    suma_mw = dff.groupby("grupo")["capacity_mw"].sum()
    suma_mw = suma_mw[suma_mw > 0]
    if not suma_mw.empty:
        suma_mw.plot(
            kind="pie",
            ax=ax2,
            autopct="%1.1f%%",
            startangle=140,
            colors=[colores_grupo.get(k, "#cccccc") for k in suma_mw.index],
            wedgeprops={"edgecolor": "white"},
        )
    ax2.set_title("Proporción por Capacidad Total [MW]")
    ax2.set_ylabel("")
    plt.tight_layout()
    st.pyplot(fig_pie)
    plt.close(fig_pie)
    st.caption("Compara cuántas plantas aporta cada bloque frente a su peso en megavatios totales.")

  
    # 2. Gráfico de dispersión con línea de tendencia y correlación
    st.subheader("2. Capacidad instalada [MW] vs. generación estimada [GWh]")

    gen_cols = [
        c for c in dff.columns
        if "estimated_generation_gwh" in c.lower()
    ]

    if gen_cols:
        gcol = gen_cols[0]

        df_sc = dff[["capacity_mw", gcol]].copy()

        df_sc["capacity_mw"] = pd.to_numeric(
            df_sc["capacity_mw"], errors="coerce"
        )

        df_sc[gcol] = pd.to_numeric(
            df_sc[gcol], errors="coerce"
        )

        df_sc = df_sc.dropna()

        df_sc = df_sc[
            (df_sc["capacity_mw"] > 0) &
            (df_sc[gcol] >= 0)
        ]

        if len(df_sc) >= 2:

            # Calcular correlación de Pearson
            correlacion = df_sc["capacity_mw"].corr(
                df_sc[gcol],
                method="pearson"
            )

            # Construir gráfico de dispersión
            fig_sc, ax_sc = plt.subplots(figsize=(9, 5))

            sns.regplot(
                data=df_sc,
                x="capacity_mw",
                y=gcol,
                scatter_kws={"alpha": 0.45, "color": "royalblue"},
                line_kws={"color": "red", "linewidth": 2},
                ax=ax_sc,
            )

            ax_sc.set_title(
                "Relación entre Capacidad Instalada y Generación Estimada"
            )
            ax_sc.set_xlabel("Capacidad Instalada [MW]")
            ax_sc.set_ylabel(f"Generación Estimada ({gcol})")

            plt.tight_layout()
            st.pyplot(fig_sc)
            plt.close(fig_sc)

            # Mostrar correlación
            if pd.notna(correlacion):

                st.metric(
                    "Correlación entre capacidad y generación",
                    f"{correlacion:.3f}"
                )

                if correlacion >= 0.7:
                    interpretacion = "positiva fuerte"
                elif correlacion >= 0.3:
                    interpretacion = "positiva moderada"
                elif correlacion > 0:
                    interpretacion = "positiva débil"
                elif correlacion <= -0.7:
                    interpretacion = "negativa fuerte"
                elif correlacion <= -0.3:
                    interpretacion = "negativa moderada"
                elif correlacion < 0:
                    interpretacion = "negativa débil"
                else:
                    interpretacion = "sin asociación lineal apreciable"

                st.info(
                    f"Se observa una asociación lineal {interpretacion} "
                    "entre la capacidad instalada y la generación estimada."
                )

            else:
                st.warning(
                    "No fue posible calcular la correlación. "
                    "Las variables pueden tener poca variabilidad."
                )

            st.caption(
                "Cada punto representa una planta de generación eléctrica. "
                "La correlación indica la dirección y la intensidad de la "
                "asociación lineal entre las variables. Esta asociación "
                "no demuestra que una variable cause cambios en la otra."
            )

        else:
            st.info(
                "No hay suficientes registros válidos para construir "
                "el gráfico de dispersión."
            )

    else:
        st.info(
            "No se encontró una columna de generación estimada "
            "en el dataset."
        )


    # 3. Gráfico de violín: Capacidad instalada [MW] por tipo de combustible (fuel1)
    st.subheader("3. Distribución de capacidad instalada [MW] por tipo de combustible")
    fig_vio, ax_vio = plt.subplots(figsize=(12, 5.5))
    sns.violinplot(
        data=dff,
        x="fuel1",
        y="capacity_mw",
        hue="fuel1",
        palette="Set2",
        legend=False,
        cut=0,
        ax=ax_vio,
    )
    ax_vio.set_title("Distribución de Capacidad Instalada (MW) por Tipo de Combustible")
    ax_vio.set_xlabel("Tipo de Combustible Principal (fuel1)")
    ax_vio.set_ylabel("Capacidad Instalada [MW]")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    st.pyplot(fig_vio)
    plt.close(fig_vio)
    st.caption(
        "Compara la dispersión y concentración de la capacidad en MW según cada combustible seleccionado."
    )

    # Exploración opcional dentro de tab2 (no suma como gráfico principal visible)
    with st.expander(
        "Exploración opcional: Evolución por año de entrada en operación (commissioning_year)"
    ):
        ren_fuels = {"Solar", "Wind", "Hydro", "Geothermal", "Biomass", "Wave and Tidal"}
        gc_fuels = {"Gas", "Coal"}
        fn_fuels = {"Gas", "Coal", "Nuclear"}

        metric_col = gen_cols[0] if gen_cols else "capacity_mw"
        metric_label = (
            f"Generación estimada ({metric_col})"
            if gen_cols
            else "Capacidad instalada [MW]"
        )

        df_ev = dff.copy()
        df_ev["commissioning_year"] = pd.to_numeric(df_ev["commissioning_year"], errors="coerce")
        df_ev["capacity_mw"] = pd.to_numeric(df_ev["capacity_mw"], errors="coerce")
        df_ev[metric_col] = pd.to_numeric(df_ev[metric_col], errors="coerce")

        df_ev = df_ev.dropna(subset=["commissioning_year"])
        df_ev["year"] = df_ev["commissioning_year"].astype(int)
        df_ev = df_ev[(df_ev["year"] >= 1900) & (df_ev["year"] <= 2026)]

        if df_ev.empty:
            st.info(
                "No hay registros con año de entrada en operación válido en los filtros actuales."
            )
        else:
            st.caption(
                "Nota: Agrupado por 'commissioning_year' (solo plantas con año reportado en los "
                "datos filtrados). No representa una serie histórica completa de generación anual "
                "ni de retiros de plantas."
            )

            ren_cnt = (
                df_ev[df_ev["fuel1"].isin(ren_fuels)]
                .groupby("year")
                .size()
                .sort_index()
            )
            gc_cnt = (
                df_ev[df_ev["fuel1"].isin(gc_fuels)]
                .groupby(["year", "fuel1"])
                .size()
                .unstack(fill_value=0)
                .sort_index()
            )

            fig_cnt, ax_cnt = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

            ax_cnt[0].bar(ren_cnt.index, ren_cnt.values)
            ax_cnt[0].set_title("Cantidad de plantas — Energías Renovables por año")
            ax_cnt[0].set_ylabel("N.º de plantas")

            bottom_gc = np.zeros(len(gc_cnt))
            for fuel in [f for f in ["Gas", "Coal"] if f in gc_cnt.columns]:
                ax_cnt[1].bar(gc_cnt.index, gc_cnt[fuel].values, bottom=bottom_gc, label=fuel)
                bottom_gc += gc_cnt[fuel].values

            ax_cnt[1].set_title("Cantidad de plantas — Gas y Carbón por año")
            ax_cnt[1].set_xlabel("Año de entrada en operación (commissioning_year)")
            ax_cnt[1].set_ylabel("N.º de plantas")
            if not gc_cnt.empty:
                ax_cnt[1].legend(title="Combustible")

            plt.tight_layout()
            st.pyplot(fig_cnt)
            plt.close(fig_cnt)

            ren_val = (
                df_ev[df_ev["fuel1"].isin(ren_fuels)]
                .groupby("year")[metric_col]
                .sum()
                .sort_index()
            )
            fn_val = (
                df_ev[df_ev["fuel1"].isin(fn_fuels)]
                .groupby(["year", "fuel1"])[metric_col]
                .sum()
                .unstack(fill_value=0)
                .sort_index()
            )

            fig_val, ax_val = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

            ax_val[0].bar(ren_val.index, ren_val.values)
            ax_val[0].set_title(f"{metric_label} — Energías Renovables por año")
            ax_val[0].set_ylabel(metric_label)

            bottom_fn = np.zeros(len(fn_val))
            for fuel in [f for f in ["Gas", "Coal", "Nuclear"] if f in fn_val.columns]:
                ax_val[1].bar(fn_val.index, fn_val[fuel].values, bottom=bottom_fn, label=fuel)
                bottom_fn += fn_val[fuel].values

            ax_val[1].set_title(f"{metric_label} — Gas, Carbón y Nuclear por año")
            ax_val[1].set_xlabel("Año de entrada en operación (commissioning_year)")
            ax_val[1].set_ylabel(metric_label)
            if not fn_val.empty:
                ax_val[1].legend(title="Combustible")

            plt.tight_layout()
            st.pyplot(fig_val)
            plt.close(fig_val)


with tab3:
    st.subheader(
        "Validación estadística: Gas vs. Carbón en capacidad instalada [MW]"
    )

    st.write(
        "Se utiliza la prueba t de Welch para evaluar si existe una "
        "diferencia estadísticamente significativa entre la capacidad "
        "instalada promedio de las plantas de Gas y Carbón."
    )

    st.markdown("**Hipótesis estadísticas**")
    st.write(
        "- H₀: las capacidades promedio de Gas y Carbón son iguales."
    )
    st.write(
        "- H₁: las capacidades promedio de Gas y Carbón son diferentes."
    )

    alpha = 0.05

    gas_vals = pd.to_numeric(
        dff.loc[dff["fuel1"] == "Gas", "capacity_mw"],
        errors="coerce"
    ).dropna()

    coal_vals = pd.to_numeric(
        dff.loc[dff["fuel1"] == "Coal", "capacity_mw"],
        errors="coerce"
    ).dropna()

    # Excluir valores no positivos
    gas_vals = gas_vals[gas_vals > 0]
    coal_vals = coal_vals[coal_vals > 0]

    if len(gas_vals) >= 2 and len(coal_vals) >= 2:

        resultado = stats.ttest_ind(
            gas_vals,
            coal_vals,
            equal_var=False
        )

        t_stat = resultado.statistic
        p_val = resultado.pvalue

        media_gas = gas_vals.mean()
        media_coal = coal_vals.mean()
        diferencia = media_gas - media_coal

        # Error estándar de la diferencia de medias
        var_gas = gas_vals.var(ddof=1)
        var_coal = coal_vals.var(ddof=1)

        error_estandar = np.sqrt(
            var_gas / len(gas_vals)
            + var_coal / len(coal_vals)
        )

        # Grados de libertad aproximados de Welch
        numerador = (
            var_gas / len(gas_vals)
            + var_coal / len(coal_vals)
        ) ** 2

        denominador = (
            (var_gas / len(gas_vals)) ** 2
            / (len(gas_vals) - 1)
            + (var_coal / len(coal_vals)) ** 2
            / (len(coal_vals) - 1)
        )

        grados_libertad = numerador / denominador

        # Intervalo de confianza del 95 %
        valor_critico = stats.t.ppf(
            1 - alpha / 2,
            grados_libertad
        )

        margen_error = valor_critico * error_estandar

        limite_inferior = diferencia - margen_error
        limite_superior = diferencia + margen_error

        st.markdown("### Resultados de la comparación")

        c1, c2, c3 = st.columns(3)

        c1.metric("Promedio Gas [MW]", f"{media_gas:,.2f}")
        c2.metric("Promedio Carbón [MW]", f"{media_coal:,.2f}")
        c3.metric("Diferencia Gas - Carbón [MW]", f"{diferencia:,.2f}")

        st.write(f"**Plantas de Gas:** {len(gas_vals):,}")
        st.write(f"**Plantas de Carbón:** {len(coal_vals):,}")
        st.write(f"**Estadístico t:** {t_stat:.4f}")
        st.write(f"**Valor p:** {p_val:.4e}")
        st.write(
            f"**Intervalo de confianza del 95 %:** "
            f"[{limite_inferior:,.2f}, {limite_superior:,.2f}] MW"
        )

        st.markdown("### Interpretación estadística")

        if p_val < alpha:
            st.success(
                "Se rechaza la hipótesis nula. Existe evidencia "
                "estadística de una diferencia entre las capacidades "
                "promedio de las plantas de Gas y Carbón en los "
                "registros seleccionados."
            )
        else:
            st.info(
                "No se rechaza la hipótesis nula. No se encontró "
                "evidencia estadística suficiente para concluir "
                "que las capacidades promedio de Gas y Carbón "
                "sean diferentes."
            )

        st.caption(
            "Se utiliza un nivel de significancia de 0,05. El intervalo "
            "de confianza corresponde a la diferencia Gas menos Carbón. "
            "La prueba identifica diferencias estadísticas, pero no "
            "demuestra que el tipo de combustible sea su causa."
        )

    else:
        st.warning(
            "Se necesitan al menos 2 plantas de Gas y 2 de Carbón "
            "con capacidad válida para realizar la comparación. "
            "Modifica los filtros para incluir ambos combustibles."
        )



with tab4:

    st.subheader("Hallazgos")

    
    # ==========================================
    # VISUALIZACIONES DE LOS HALLAZGOS
    # ==========================================

    st.markdown("---")
    st.subheader("Visualizaciones que respaldan los hallazgos")

    # GRÁFICO 1: Cantidad de plantas por grupo energético

    resumen = (
        dff.groupby("grupo")
        .agg(
            cantidad_plantas=("grupo", "size"),
            capacidad_instalada=("capacity_mw", "sum")
        )
        .reset_index()
    )

    st.markdown("#### 1. Cantidad de plantas por fuente energética")

    st.bar_chart(
        resumen.set_index("grupo")["cantidad_plantas"],
        y_label="Cantidad de plantas",
        x_label="Grupo energético"
    )

    st.caption(
        "Este gráfico permite comparar cuántas plantas existen "
        "en cada grupo de fuentes energéticas seleccionado."
    )

    st.markdown("#### Capacidad instalada por fuente energética")

    st.bar_chart(
        resumen.set_index("grupo")["capacidad_instalada"],
        y_label="Capacidad instalada (MW)",
        x_label="Grupo energético"
    )

    # GRÁFICO 2: Capacidad instalada frente a generación estimada

    
    st.markdown("#### 2. Capacidad instalada vs. generación estimada")

    # Seleccionar las variables necesarias y eliminar valores vacíos
    columnas_scatter = [
        "capacity_mw",
        "estimated_generation_gwh"
    ]

    datos_scatter = dff[columnas_scatter].dropna()

    # Excluir capacidades negativas o iguales a cero
    # y generaciones estimadas negativas
    datos_scatter = datos_scatter[
        (datos_scatter["capacity_mw"] > 0) &
        (datos_scatter["estimated_generation_gwh"] >= 0)
    ]

    if len(datos_scatter) >= 2:

        # Calcular correlación de Pearson
        correlacion = datos_scatter[
            "capacity_mw"
        ].corr(
            datos_scatter["estimated_generation_gwh"],
            method="pearson"
        )

        # Mostrar gráfico de dispersión
        st.scatter_chart(
            datos_scatter,
            x="capacity_mw",
            y="estimated_generation_gwh",
            x_label="Capacidad instalada (MW)",
            y_label="Generación estimada (GWh)"
        )

        # Mostrar coeficiente de correlación
        if pd.notna(correlacion):

            st.metric(
                "Correlación entre capacidad y generación",
                f"{correlacion:.3f}"
            )

            # Interpretar la intensidad y dirección
            if correlacion >= 0.7:
                interpretacion = "asociación positiva fuerte"
            elif correlacion >= 0.3:
                interpretacion = "asociación positiva moderada"
            elif correlacion > 0:
                interpretacion = "asociación positiva débil"
            elif correlacion <= -0.7:
                interpretacion = "asociación negativa fuerte"
            elif correlacion <= -0.3:
                interpretacion = "asociación negativa moderada"
            elif correlacion < 0:
                interpretacion = "asociación negativa débil"
            else:
                interpretacion = "ausencia de asociación lineal"

            st.info(
                f"**Interpretación:** Los datos muestran una "
                f"{interpretacion} entre la capacidad instalada "
                f"y la generación estimada."
            )

        else:
            st.warning(
                "No fue posible calcular la correlación. "
                "Verifica que las variables tengan suficiente "
                "variabilidad."
            )

        # Explicación para audiencia no técnica
        st.caption(
            "Cada punto representa una planta de generación eléctrica. "
            "El coeficiente de correlación indica la dirección y la "
            "intensidad de la asociación lineal entre las dos variables. "
            "Un valor positivo indica que ambas tienden a aumentar juntas; "
            "un valor negativo indica que tienden a moverse en direcciones "
            "opuestas. Esta asociación no demuestra que una variable "
            "cause cambios en la otra."
        )

    else:
        st.info(
            "No hay suficientes datos disponibles para construir "
            "el gráfico de dispersión y calcular la correlación "
            "con los filtros seleccionados. Se necesitan al menos "
            "dos registros válidos."
        )



    # ==========================================
    # CALCULAR PORCENTAJES DINÁMICOS
    # ==========================================

    # Porcentaje de plantas que pertenecen a energías renovables
    cantidad_renovables = (dff["grupo"] == "Renovables").sum()

    porcentaje_renovables = (
        cantidad_renovables / len(dff) * 100
        if len(dff) > 0 else 0
    )

    # Porcentaje de capacidad instalada de Carbón y Gas
    capacidad_total = dff["capacity_mw"].sum()

    capacidad_carbon_gas = dff.loc[
        dff["grupo"] == "Carbón y Gas",
        "capacity_mw"
    ].sum()

    porcentaje_carbon_gas = (
        capacidad_carbon_gas / capacidad_total * 100
        if capacidad_total > 0 else 0
    )

    # ==========================================
    # MOSTRAR RESULTADOS CALCULADOS
    # ==========================================

    st.markdown("### Indicadores de los datos seleccionados")

    col1, col2 = st.columns(2)

    col1.metric(
        "Plantas de energías renovables",
        f"{porcentaje_renovables:.1f}%"
    )

    col2.metric(
        "Capacidad instalada de Carbón y Gas",
        f"{porcentaje_carbon_gas:.1f}%"
    )

    # ==========================================
    # NARRATIVA DINÁMICA
    # ==========================================

    st.markdown(
        f"""
        **¿Qué analicé?**

        Revisé la información de plantas de generación eléctrica
        a nivel mundial de la *Global Power Plant Database*,
        considerando el tipo de combustible principal, la
        capacidad instalada en megavatios (MW) y la generación
        estimada en gigavatios-hora (GWh).

        **¿Qué encontré?**

        Al contrastar los resultados se observa que las energías
        renovables representan el **{porcentaje_renovables:.1f}%**
        de las plantas incluidas en los filtros seleccionados.
        Por otra parte, las plantas de Carbón y Gas concentran
        el **{porcentaje_carbon_gas:.1f}%** de la capacidad
        instalada total de esa selección.

        Esto muestra que la cantidad de plantas y la capacidad
        instalada son indicadores diferentes. Una fuente puede
        tener muchas plantas, pero no necesariamente concentrar
        la mayor capacidad instalada.

        Asimismo, en el gráfico de dispersión se observa una
        asociación entre la capacidad instalada y la generación
        estimada. En el gráfico de violín se puede comparar la
        distribución de capacidad entre los diferentes tipos
        de combustible.

        **¿Qué significa?**

        Los resultados permiten identificar diferencias en la
        distribución de la infraestructura energética mundial.
        Sin embargo, estos datos no demuestran que un tipo de
        combustible cause por sí mismo una mayor capacidad o
        generación. También es importante considerar las
        características de cada país y de cada tecnología.

        **¿Qué se recomendaría?**

        Para evaluar proyectos o políticas energéticas, conviene
        analizar simultáneamente el número de plantas y su
        capacidad instalada en MW. También es recomendable
        complementar estos resultados con información local
        de operación, disponibilidad del recurso y costos
        antes de tomar decisiones.
        """
    )
