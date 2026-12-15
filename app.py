import io
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sortament_db import get_full_sortament

st.set_page_config(page_title="Итерационный подбор сечений фермы (СП 16.13330)", layout="wide")
st.title("Автоматический подбор сечений элементов фермы по СП 16.13330")

SORTAMENT = get_full_sortament()

STEEL_RY = {
    "С235": 230.0,
    "С245": 240.0,
    "С255": 245.0,
    "С345": 320.0,
    "С355": 345.0,
    "С390": 380.0,
}

MU_DEFAULT = {
    "Нижний пояс": 1.0,
    "Верхний пояс": 1.0,
    "Опорная стойка": 1.0,
    "Стойка": 0.8,
    "Раскос": 0.8,
}

def build_catalog_list():
    """Универсальный разбор SORTAMENT из sortament_db.py."""
    items = []

    def parse_entry(name, vals):
        if isinstance(vals, dict):
            for sub_name, sub_vals in vals.items():
                parse_entry(f"{name}: {sub_name}", sub_vals)
            return
        if isinstance(vals, (tuple, list)):
            nums = []
            for x in vals:
                try:
                    nums.append(float(x))
                except (ValueError, TypeError):
                    pass
            if len(nums) >= 2:
                A_cm2 = nums[0]
                i_min = nums[-1]
                b_mm = nums[1] if len(nums) >= 3 else 0.0
                h_mm = nums[2] if len(nums) >= 4 else b_mm
                if A_cm2 > 0 and i_min > 0:
                    items.append({
                        "name": str(name),
                        "A_cm2": A_cm2,
                        "b_mm": b_mm,
                        "h_mm": h_mm,
                        "i_min": i_min,
                        "mass": round(A_cm2 * 0.785, 2),
                    })

    for k, v in SORTAMENT.items():
        if "своё" not in str(k).lower():
            parse_entry(k, v)

    items.sort(key=lambda x: (x["A_cm2"], -x["i_min"]))
    return items

CATALOG_ITEMS = build_catalog_list()
CATALOG_MAP = {it["name"]: it for it in CATALOG_ITEMS}

def filter_catalog_by_type(type_filter):
    """Разделяет полые трубы со стенкой, сплошной прокат и фасонные профили."""
    if type_filter == "Все профили из базы":
        return CATALOG_ITEMS

    is_solid = lambda n: ("2591" in n or "2590" in n or "полоса" in n.lower())
    no_solid = [it for it in CATALOG_ITEMS if not is_solid(it["name"])]

    if "Трубы квадратные (со стенкой" in type_filter:
        res = [it for it in no_solid if "квадрат" in it["name"].lower() or "8639" in it["name"]]
        return res if res else no_solid

    if "Трубы прямоугольные (со стенкой" in type_filter:
        res = [it for it in no_solid if "прямоугол" in it["name"].lower() or "8645" in it["name"]]
        return res if res else no_solid

    if "Трубы круглые (со стенкой" in type_filter:
        res = [
            it for it in no_solid
            if ("труба" in it["name"].lower() or "10704" in it["name"] or "8732" in it["name"] or "круг" in it["name"].lower())
            and "квадрат" not in it["name"].lower()
            and "прямоугол" not in it["name"].lower()
        ]
        return res if res else no_solid

    if "Квадрат сплошной" in type_filter:
        res = [it for it in CATALOG_ITEMS if "2591" in it["name"] or ("квадрат" in it["name"].lower() and "труба" not in it["name"].lower())]
        return res if res else CATALOG_ITEMS

    if "Круг сплошной" in type_filter:
        res = [it for it in CATALOG_ITEMS if "2590" in it["name"] or ("круг" in it["name"].lower() and "труба" not in it["name"].lower())]
        return res if res else CATALOG_ITEMS

    kw_map = {
        "Уголки парные тавром (2L)": "2L",
        "Уголки равнополочные (ГОСТ 8509)": "L ",
        "Двутавры (ГОСТ Р 57837 / 8239)": "двутавр",
        "Швеллеры (ГОСТ 8240)": "швеллер",
    }
    kw = kw_map.get(type_filter, "").lower()
    res = [it for it in no_solid if kw in it["name"].lower()]
    return res if res else no_solid

def calc_phi_sp16(lam, Ry_mpa, E_mpa=206000.0):
    """Коэффициент продольного изгиба phi по СП 16.13330 (тип сечения b)."""
    if lam <= 1e-6:
        return 1.0
    lam_bar = lam * math.sqrt(Ry_mpa / E_mpa)
    if lam_bar <= 0.4:
        return 1.0
    alpha = 0.04
    beta = 0.09
    delta = 9.87 * (1.0 - alpha + beta * lam_bar) + lam_bar ** 2
    phi = 0.5 * (delta - math.sqrt(max(0.0, delta ** 2 - 39.48 * (lam_bar ** 2)))) / (lam_bar ** 2)
    return min(1.0, max(0.05, phi))

def get_lambda_max(group, N_kn, Ry_mpa, E_mpa=206000.0, alpha_k=1.0):
    """Предельная гибкость по СП 16.13330 (табл. 32 и 33)."""
    alpha = max(0.5, min(1.0, alpha_k))
    if N_kn < -1e-4:
        if group in ("Верхний пояс", "Опорная стойка"):
            return 180.0 - 60.0 * alpha
        return 210.0 - 60.0 * alpha
    else:
        if group in ("Нижний пояс", "Верхний пояс", "Опорная стойка"):
            return 250.0
        return 350.0

def get_default_truss():
    """Стартовая ферма (14 узлов, 31 стержень, L=18 м)."""
    nodes = []
    for i in range(7):
        nodes.append({"Узел": i, "X, м": i * 3.0, "Y, м": 0.0, "Z, м": 0.0,
                      "Опора X": (i == 0), "Опора Y": True, "Опора Z": (i in (0, 6))})
    for i in range(7):
        nodes.append({"Узел": 7 + i, "X, м": i * 3.0, "Y, м": 0.0, "Z, м": 3.0,
                      "Опора X": False, "Опора Y": True, "Опора Z": False})

    sq_list = filter_catalog_by_type("Трубы квадратные (со стенкой, ГОСТ 30245 / 8639)")
    default_prof = sq_list[len(sq_list) // 3]["name"] if sq_list else (CATALOG_ITEMS[0]["name"] if CATALOG_ITEMS else "")
    pairs = [
        (0, 1, "Нижний пояс"), (1, 2, "Нижний пояс"), (2, 3, "Нижний пояс"),
        (3, 4, "Нижний пояс"), (4, 5, "Нижний пояс"), (5, 6, "Нижний пояс"),
        (7, 8, "Верхний пояс"), (8, 9, "Верхний пояс"), (9, 10, "Верхний пояс"),
        (10, 11, "Верхний пояс"), (11, 12, "Верхний пояс"), (12, 13, "Верхний пояс"),
        (0, 7, "Опорная стойка"), (1, 8, "Стойка"), (2, 9, "Стойка"),
        (3, 10, "Стойка"), (4, 11, "Стойка"), (5, 12, "Стойка"), (6, 13, "Опорная стойка"),
        (0, 8, "Раскос"), (1, 7, "Раскос"), (1, 9, "Раскос"), (2, 8, "Раскос"),
        (2, 10, "Раскос"), (3, 9, "Раскос"), (3, 11, "Раскос"), (4, 10, "Раскос"),
        (4, 12, "Раскос"), (5, 11, "Раскос"), (5, 13, "Раскос"), (6, 12, "Раскос"),
    ]
    elems = [
        {"Стержень": idx + 1, "Узел 1": u1, "Узел 2": u2, "Группа": grp, "Начальный профиль": default_prof}
        for idx, (u1, u2, grp) in enumerate(pairs)
    ]
    loads = [
        {"Узел": 8, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -10.0},
        {"Узел": 9, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -10.0},
        {"Узел": 10, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -10.0},
        {"Узел": 11, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -10.0},
        {"Узел": 12, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -10.0},
        {"Узел": 1, "Fx, кН": 50.0, "Fy, кН": 0.0, "Fz, кН": -100.0},
    ]
    return pd.DataFrame(nodes), pd.DataFrame(elems), pd.DataFrame(loads)
with st.sidebar:
    st.header("1. Нормы и сортамент для подбора")
    steel_grade = st.selectbox("Марка стали (СП 16.13330):", list(STEEL_RY.keys()), index=1)
    gamma_c = st.number_input("Коэф. условий работы γc:", 0.70, 1.10, 1.00, 0.05)
    type_filter = st.selectbox("Тип сечений для подбора:", [
        "Трубы квадратные (со стенкой, ГОСТ 30245 / 8639)",
        "Трубы прямоугольные (со стенкой, ГОСТ 30245 / 8645)",
        "Трубы круглые (со стенкой, ГОСТ 10704 / 8732)",
        "Квадрат сплошной (ГОСТ 2591-2006)",
        "Круг сплошной (ГОСТ 2590-2006)",
        "Уголки парные тавром (2L)",
        "Уголки равнополочные (ГОСТ 8509)",
        "Двутавры (ГОСТ Р 57837 / 8239)",
        "Швеллеры (ГОСТ 8240)",
        "Все профили из базы",
    ])
    unify_by_group = st.checkbox("Унифицировать сечение внутри каждой группы", value=True)
    add_sw = st.checkbox("Учитывать собственный вес при пересчёте", value=True)

    st.header("2. Загрузка фермы из Excel (.xlsx)")
    up_file = st.file_uploader("Загрузить листы 'Узлы', 'Стержни', 'Нагрузки':", type=["xlsx"])
    if up_file is not None:
        try:
            xl = pd.ExcelFile(up_file)
            st.session_state["opt_nodes"] = xl.parse("Узлы")
            e_up = xl.parse("Стержни")
            if "Начальный профиль" not in e_up.columns and "Профиль" in e_up.columns:
                e_up = e_up.rename(columns={"Профиль": "Начальный профиль"})
            st.session_state["opt_elems"] = e_up
            st.session_state["opt_loads"] = xl.parse("Нагрузки")
            st.success("Ферма успешно загружена!")
        except Exception as e:
            st.error(f"Ошибка чтения Excel: {e}")

if "opt_nodes" not in st.session_state:
    nd, ed, ld = get_default_truss()
    st.session_state["opt_nodes"] = nd
    st.session_state["opt_elems"] = ed
    st.session_state["opt_loads"] = ld

target_k_dict = {
    "Нижний пояс": 1.0,
    "Верхний пояс": 1.0,
    "Опорная стойка": 1.0,
    "Стойка": 1.0,
    "Раскос": 1.0,
}

tab1, tab2, tab3 = st.tabs([
    "📝 Исходная геометрия, раскрепление и нагрузки",
    "📊 Подобранные сечения и проверки СП 16",
    "📐 Плоская 2D-схема и сводка проверок"
])

with tab1:
    st.subheader("Раскрепление поясов из плоскости фермы (табл. 31б СП 16.13330)")
    b_col1, b_col2 = st.columns(2)
    brace_options = {
        "В каждом узле панели (lef,y = 1.0 · L_панели)": 1.0,
        "Через 1 узел / через панель (lef,y = 2.0 · L_панели)": 2.0,
        "Через 2 узла (lef,y = 3.0 · L_панели)": 3.0,
        "Без промежуточных раскреплений (весь пролёт, 6.0 · L_панели)": 6.0,
    }
    with b_col1:
        top_brace_lbl = st.selectbox("Раскрепление верхнего пояса из плоскости:", list(brace_options.keys()), index=0)
    with b_col2:
        bot_brace_lbl = st.selectbox("Раскрепление нижнего пояса из плоскости:", list(brace_options.keys()), index=3)

    brace_mult = {
        "Верхний пояс": brace_options[top_brace_lbl],
        "Нижний пояс": brace_options[bot_brace_lbl],
        "Опорная стойка": 1.0,
        "Стойка": 0.8,
        "Раскос": 0.8,
    }

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.subheader("Узлы и опоры")
        nodes_df = st.data_editor(st.session_state["opt_nodes"], num_rows="dynamic", use_container_width=True, key="ed_onodes")
        st.subheader("Узловые нагрузки (кН)")
        loads_df = st.data_editor(st.session_state["opt_loads"], num_rows="dynamic", use_container_width=True, key="ed_oloads")
    with c2:
        st.subheader("Стержни фермы (группы и начальные профили)")
        elems_df = st.data_editor(
            st.session_state["opt_elems"],
            num_rows="dynamic",
            use_container_width=True,
            key="ed_oelems",
            column_config={
                "Группа": st.column_config.SelectboxColumn(
                    "Группа",
                    options=["Нижний пояс", "Верхний пояс", "Опорная стойка", "Стойка", "Раскос"],
                    required=True
                ),
                "Начальный профиль": st.column_config.SelectboxColumn(
                    "Начальный профиль",
                    options=[it["name"] for it in CATALOG_ITEMS],
                    required=True
                ),
            }
        )

try:
    allowed_cat = filter_catalog_by_type(type_filter)
    Ry_val = STEEL_RY[steel_grade]
    res_df, log_df, coords, U_vec, init_mass = optimize_truss_sections(
        nodes_df, elems_df, loads_df,
        target_k_dict=target_k_dict,
        allowed_catalog=allowed_cat,
        Ry_mpa=Ry_val,
        gamma_c=gamma_c,
        unify_by_group=unify_by_group,
        add_sw=add_sw,
        brace_mult=brace_mult
    )

    with tab2:
        m1, m2, m3, m4 = st.columns(4)
        tot_mass = res_df["Масса, кг"].sum()
        max_k_init = res_df["Исх. K_исп"].max()
        max_k_new = res_df["Нов. K_исп"].max()
        max_uz = abs(U_vec.reshape((-1, 3))[:, 2]).max() * 1000.0
        m1.metric("Масса фермы (Было → Стало)", f"{tot_mass:.1f} кг", delta=f"{tot_mass - init_mass:+.1f} кг (было {init_mass:.1f})")
        m2.metric("Макс. K_исп (Было → Стало)", f"{max_k_new:.3f}", delta=f"{max_k_new - max_k_init:+.3f} (было {max_k_init:.3f})", delta_color="inverse")
        m3.metric("Макс. вертикальный прогиб", f"{max_uz:.2f} мм")
        m4.metric("Итераций подбора", f"{len(log_df)}")

        st.subheader("Ведомость подобранных сечений и проверок (СП 16.13330.2017)")
        show_df = res_df.drop(columns=["_i1", "_i2"])
        st.dataframe(show_df, use_container_width=True, hide_index=True)

        c_l1, c_l2 = st.columns([1.2, 1])
        with c_l1:
            st.markdown("**Сводка подобранных профилей по группам**")
            grp_summary = show_df.groupby(["Группа", "Подобранный профиль"], as_index=False).agg(
                Кол_во=("Стержень", "count"),
                Общая_длина_м=("Длина L, м", "sum"),
                Масса_группы_кг=("Масса, кг", "sum"),
                Нов_K_исп=("Нов. K_исп", "max"),
            )
            st.dataframe(grp_summary, use_container_width=True, hide_index=True)
        with c_l2:
            st.markdown("**Ход сходимости итерационного подбора**")
            st.dataframe(log_df, use_container_width=True, hide_index=True)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            show_df.to_excel(writer, sheet_name="Подбор сечений", index=False)
            grp_summary.to_excel(writer, sheet_name="Сводка по группам", index=False)
            nodes_df.to_excel(writer, sheet_name="Узлы", index=False)
            loads_df.to_excel(writer, sheet_name="Нагрузки", index=False)
        st.download_button(
            "📥 Скачать ведомость подобранных сечений (.xlsx)",
            data=buf.getvalue(),
            file_name="podbor_secheniy_fermy.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    with tab3:
        st.subheader("Плоская 2D-схема загруженности стержней фермы (X–Z)")
        fig2d = go.Figure()

        for _, r in res_df.iterrows():
            p1, p2 = coords[int(r["_i1"])], coords[int(r["_i2"])]
            st_num = int(r["Стержень"])
            k_val = float(r["Нов. K_исп"])

            if k_val > 1.0:
                col_c = "crimson"
            elif k_val > 0.90:
                col_c = "darkorange"
            elif k_val >= 0.70:
                col_c = "seagreen"
            else:
                col_c = "royalblue"

            fig2d.add_trace(go.Scatter(
                x=[p1[0], p2[0]],
                y=[p1[2], p2[2]],
                mode="lines",
                line=dict(color=col_c, width=4.0),
                name=f"Ст.{st_num} ({r['Группа']}): K_исп = {k_val:.3f}",
                hoverinfo="name",
                showlegend=False
            ))

            t_pos = 0.32 if r["Группа"] == "Раскос" else 0.50
            tx = p1[0] + t_pos * (p2[0] - p1[0])
            tz = p1[2] + t_pos * (p2[2] - p1[2])
            fig2d.add_annotation(
                x=tx, y=tz,
                text=f"<b>{st_num}</b>",
                showarrow=False,
                font=dict(size=10, color=col_c),
                bgcolor="rgba(255, 255, 255, 0.85)",
                borderpad=1.5
            )

        fig2d.add_trace(go.Scatter(
            x=nodes_df["X, м"],
            y=nodes_df["Z, м"],
            mode="markers+text",
            text=nodes_df["Узел"].astype(int).astype(str),
            textposition="top center",
            textfont=dict(size=11, color="black"),
            marker=dict(size=7, color="black"),
            hoverinfo="text",
            showlegend=False
        ))

        for _, n_in in nodes_df.iterrows():
            ox, oz = float(n_in["X, м"]), float(n_in["Z, м"])
            if bool(n_in.get("Опора X", False)) and bool(n_in.get("Опора Z", False)):
                fig2d.add_trace(go.Scatter(
                    x=[ox], y=[oz - 0.14], mode="markers",
                    marker=dict(symbol="triangle-up", size=14, color="crimson"),
                    hoverinfo="skip", showlegend=False
                ))
            elif bool(n_in.get("Опора Z", False)):
                fig2d.add_trace(go.Scatter(
                    x=[ox], y=[oz - 0.14], mode="markers",
                    marker=dict(symbol="triangle-up", size=14, color="darkorange"),
                    hoverinfo="skip", showlegend=False
                ))

        fig2d.update_layout(
            xaxis=dict(title="X, м", showgrid=True, zeroline=False),
            yaxis=dict(title="Z, м", showgrid=True, zeroline=False, scaleanchor="x", scaleratio=1),
            height=460,
            margin=dict(l=20, r=20, t=20, b=20),
            plot_bgcolor="white"
        )
        st.plotly_chart(fig2d, use_container_width=True, key="flat_2d_opt_tab3")
        st.caption("Цвета стержней: 🟢 зелёный — высокая загрузка (0.70–0.90); 🔵 синий — запас по гибкости/устойчивости (< 0.70); 🟠 оранжевый — предельная загрузка (0.90–1.00); 🔴 красный — перегрузка (> 1.0).")

        st.subheader("Сводка коэффициентов использования по проверкам и сравнение с 1,0")
        k_check_df = pd.DataFrame({
            "№ стержня": res_df["Стержень"].astype(int),
            "Группа": res_df["Группа"],
            "Подобранный профиль": res_df["Подобранный профиль"],
            "Усилие N, кН": res_df["Усилие N, кН"],
            "K_исп (прочность)": res_df["K прочн."],
            "K_исп (устойчивость)": res_df["K устойч."],
            "K_исп (гибкость)": res_df["K гибк."],
            "Наибольший K_исп": res_df["Нов. K_исп"],
            "Запас до 1,0 (1 - K_макс)": (1.0 - res_df["Нов. K_исп"]).round(3),
            "Сравнение с 1,0": res_df["Нов. K_исп"].apply(
                lambda k: f"✅ {k:.3f} ≤ 1,0 (проходит)" if k <= 1.0 else f"❌ {k:.3f} > 1,0 (не проходит)"
            ),
        })
        st.dataframe(k_check_df, use_container_width=True, hide_index=True)

except Exception as exc:
    st.error(f"Ошибка расчёта: {exc}")
