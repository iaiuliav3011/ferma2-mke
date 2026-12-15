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
    """Разделяет полые трубы со стенкой по геометрии сечения (b x h) и фасонный прокат."""
    if type_filter == "Все профили из базы":
        return CATALOG_ITEMS

    is_solid = lambda n: ("2591" in n or "2590" in n or "полоса" in n.lower())
    no_solid = [it for it in CATALOG_ITEMS if not is_solid(it["name"])]

    # Все полые трубы (ГОСТ 30245, 8639, 8645, 10704, 8732, 3262 или со словом 'труба')
    all_pipes = [
        it for it in no_solid
        if any(w in it["name"].lower() for w in ("труба", "30245", "8639", "8645", "10704", "8732", "3262"))
    ]

    if "Трубы квадратные (со стенкой" in type_filter:
        round_marks = ("кр.", "кр ", "круг", "ø", "10704", "8732", "3262", "32931")
        res = [
            it for it in all_pipes
            if not any(rm in it["name"].lower() for rm in round_marks)
            and (
                any(sq in it["name"].lower() for sq in ("кв.", "кв ", "квадрат", "8639"))
                or (it["b_mm"] > 0 and it["h_mm"] > 0 and abs(it["b_mm"] - it["h_mm"]) < 0.1)
            )
        ]
        return res if res else all_pipes


    if "Трубы прямоугольные (со стенкой" in type_filter:
        res = [
            it for it in all_pipes
            if ("прям" in it["name"].lower() or "8645" in it["name"])
            or (it["b_mm"] > 0 and it["h_mm"] > 0 and abs(it["b_mm"] - it["h_mm"]) >= 0.1)
        ]
        return res if res else all_pipes

    if "Трубы круглые (со стенкой" in type_filter:
        res = [
            it for it in all_pipes
            if any(w in it["name"].lower() for w in ("10704", "8732", "3262", "кр.", "круг", "ø"))
            or (it["b_mm"] > 0 and it["h_mm"] <= 0.1)
            or ("x" not in it["name"].lower() and "х" not in it["name"].lower())
        ]
        return res if res else all_pipes

    if "Квадрат сплошной" in type_filter:
        res = [it for it in CATALOG_ITEMS if "2591" in it["name"] or ("квадрат" in it["name"].lower() and "труба" not in it["name"].lower())]
        return res if res else CATALOG_ITEMS

    if "Круг сплошной" in type_filter:
        res = [it for it in CATALOG_ITEMS if "2590" in it["name"] or ("круг" in it["name"].lower() and "труба" not in it["name"].lower())]
        return res if res else CATALOG_ITEMS

    kw_map = {
        "Уголки парные тавром (2L)": ("2l", "спарен"),
        "Уголки равнополочные (ГОСТ 8509)": ("l ", "уголок", "8509"),
        "Двутавры (ГОСТ Р 57837 / 8239)": ("двутавр", "57837", "8239", "26020"),
        "Швеллеры (ГОСТ 8240)": ("швеллер", "8240"),
    }
    kws = kw_map.get(type_filter, ())
    res = [
        it for it in no_solid
        if any(w in it["name"].lower() for w in kws)
        and not ("Уголки равнополочные" in type_filter and it["name"].lower().startswith("2l"))
    ]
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
def solve_truss_fem(nodes_df, elems_df, loads_df, profiles_list, E_mpa=206000.0, add_sw=False):
    """Статический МКЭ-расчёт фермы."""
    node_ids = nodes_df["Узел"].astype(int).tolist()
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)
    ndof = 3 * n_nodes
    coords = nodes_df[["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()

    fixed_dofs = set()
    for idx, r in nodes_df.iterrows():
        if bool(r.get("Опора X", False)):
            fixed_dofs.add(3 * idx)
        if bool(r.get("Опора Y", False)):
            fixed_dofs.add(3 * idx + 1)
        if bool(r.get("Опора Z", False)):
            fixed_dofs.add(3 * idx + 2)
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

    F = np.zeros(ndof)
    for _, lr in loads_df.iterrows():
        nid = int(lr["Узел"])
        if nid in id_to_idx:
            i = id_to_idx[nid]
            F[3 * i] += float(lr.get("Fx, кН", 0.0))
            F[3 * i + 1] += float(lr.get("Fy, кН", 0.0))
            F[3 * i + 2] += float(lr.get("Fz, кН", 0.0))

    K = np.zeros((ndof, ndof))
    E_kpa = E_mpa * 1e3
    elem_geom = []

    for idx, er in elems_df.iterrows():
        u1, u2 = int(er["Узел 1"]), int(er["Узел 2"])
        i1, i2 = id_to_idx[u1], id_to_idx[u2]
        dX = coords[i2] - coords[i1]
        L = float(np.linalg.norm(dX))
        if L < 1e-8:
            raise ValueError(f"Нулевая длина стержня {er['Стержень']} ({u1}–{u2})")

        prof_info = CATALOG_MAP.get(profiles_list[idx], CATALOG_ITEMS[0])
        A_m2 = prof_info["A_cm2"] * 1e-4

        if add_sw:
            w_kn = (prof_info["mass"] * 9.81 / 1000.0) * L * 1.05
            F[3 * i1 + 2] -= 0.5 * w_kn
            F[3 * i2 + 2] -= 0.5 * w_kn

        n_vec = dX / L
        Ke = (E_kpa * A_m2 / L) * np.outer(n_vec, n_vec)

        d1 = slice(3 * i1, 3 * i1 + 3)
        d2 = slice(3 * i2, 3 * i2 + 3)
        K[d1, d1] += Ke
        K[d1, d2] -= Ke
        K[d2, d1] -= Ke
        K[d2, d2] += Ke

        elem_geom.append((i1, i2, L, n_vec, prof_info))

    K_ff = K[np.ix_(free_dofs, free_dofs)]
    U = np.zeros(ndof)
    U[free_dofs] = np.linalg.solve(K_ff, F[free_dofs])

    forces_kn = []
    for i1, i2, L, n_vec, prof_info in elem_geom:
        du = U[3 * i2:3 * i2 + 3] - U[3 * i1:3 * i1 + 3]
        eps = float(np.dot(n_vec, du)) / L
        forces_kn.append(E_kpa * (prof_info["A_cm2"] * 1e-4) * eps)

    return U, forces_kn, elem_geom

def check_element_sp16(N_kn, L_m, group, prof_info, Ry_mpa, gamma_c, E_mpa=206000.0, brace_mult=None):
    """Проверяет стержень по СП 16 с учётом раскрепления поясов из плоскости фермы."""
    A_cm2 = prof_info["A_cm2"]
    i_min = prof_info["i_min"]
    mu_x = MU_DEFAULT.get(group, 1.0)
    mu_y = brace_mult.get(group, mu_x) if brace_mult else mu_x

    lefx_cm = mu_x * L_m * 100.0
    lefy_cm = mu_y * L_m * 100.0
    lam_x = lefx_cm / i_min
    lam_y = lefy_cm / i_min
    lam = max(lam_x, lam_y)

    N_limit_str = (A_cm2 * 1e-4) * (Ry_mpa * 1e3) * gamma_c
    k_str = abs(N_kn) / N_limit_str if N_limit_str > 0 else 999.0

    if N_kn < -1e-4:
        phi_x = calc_phi_sp16(lam_x, Ry_mpa, E_mpa)
        phi_y = calc_phi_sp16(lam_y, Ry_mpa, E_mpa)
        phi = min(phi_x, phi_y)
        k_stab = abs(N_kn) / (phi * N_limit_str) if (phi * N_limit_str) > 0 else 999.0
    else:
        phi = 1.0
        k_stab = 0.0

    alpha_k = max(0.5, min(1.0, max(k_str, k_stab)))
    lam_max = get_lambda_max(group, N_kn, Ry_mpa, E_mpa, alpha_k)
    k_lam = lam / lam_max if lam_max > 0 else 999.0

    k_max = max(k_str, k_stab, k_lam)
    return {
        "k_str": k_str,
        "k_stab": k_stab,
        "k_lam": k_lam,
        "k_max": k_max,
        "lam": lam,
        "lam_x": lam_x,
        "lam_y": lam_y,
        "lam_max": lam_max,
        "phi": phi,
        "mu_y": mu_y,
    }

def optimize_truss_sections(
    nodes_df, elems_df, loads_df,
    target_k_dict, allowed_catalog,
    Ry_mpa=240.0, gamma_c=1.0, unify_by_group=False,
    add_sw=False, brace_mult=None, max_outer_iter=15
):
    """Итерационный подбор минимальных сечений под K_исп <= 1.0."""
    nodes_df = pd.DataFrame(nodes_df).dropna(subset=["Узел", "X, м", "Y, м", "Z, м"]).reset_index(drop=True)
    elems_df = pd.DataFrame(elems_df).dropna(subset=["Узел 1", "Узел 2"]).reset_index(drop=True)
    loads_df = pd.DataFrame(loads_df).dropna(subset=["Узел"]).fillna(0.0).reset_index(drop=True)

    current_profiles = elems_df["Начальный профиль"].tolist()
    iter_log = []

    _, init_forces_kn, init_geom = solve_truss_fem(
        nodes_df, elems_df, loads_df, current_profiles, add_sw=add_sw
    )
    init_k_list = []
    init_mass_list = []
    for idx, er in elems_df.iterrows():
        grp = str(er.get("Группа", "Раскос"))
        prof_init = init_geom[idx][4]
        chk_init = check_element_sp16(
            init_forces_kn[idx], init_geom[idx][2], grp, prof_init, Ry_mpa, gamma_c, brace_mult=brace_mult
        )
        init_k_list.append(round(chk_init["k_max"], 3))
        init_mass_list.append(prof_init["mass"] * init_geom[idx][2])

    for outer_it in range(1, max_outer_iter + 1):
        U, forces_kn, elem_geom = solve_truss_fem(
            nodes_df, elems_df, loads_df, current_profiles, add_sw=add_sw
        )

        picked_profiles = []
        for idx, er in elems_df.iterrows():
            grp = str(er.get("Группа", "Раскос"))
            k_target = float(target_k_dict.get(grp, 1.0))
            N_kn = forces_kn[idx]
            L_m = elem_geom[idx][2]

            chosen = allowed_catalog[-1]["name"]
            for cand in allowed_catalog:
                chk = check_element_sp16(
                    N_kn, L_m, grp, cand, Ry_mpa, gamma_c, brace_mult=brace_mult
                )
                if chk["k_max"] <= k_target:
                    chosen = cand["name"]
                    break
            picked_profiles.append(chosen)

        if unify_by_group:
            group_max_prof = {}
            for idx, er in elems_df.iterrows():
                grp = str(er.get("Группа", "Раскос"))
                cand_info = CATALOG_MAP[picked_profiles[idx]]
                if grp not in group_max_prof or cand_info["A_cm2"] > CATALOG_MAP[group_max_prof[grp]]["A_cm2"]:
                    group_max_prof[grp] = picked_profiles[idx]
            picked_profiles = [group_max_prof[str(er.get("Группа", "Раскос"))] for _, er in elems_df.iterrows()]

        total_mass = sum(
            CATALOG_MAP[picked_profiles[i]]["mass"] * elem_geom[i][2]
            for i in range(len(elems_df))
        )
        changed = sum(1 for a, b in zip(current_profiles, picked_profiles) if a != b)
        iter_log.append({
            "Итерация": outer_it,
            "Изменено стержней": changed,
            "Общая масса фермы, кг": round(total_mass, 1),
        })

        current_profiles = picked_profiles
        if changed == 0:
            break

    U, forces_kn, elem_geom = solve_truss_fem(
        nodes_df, elems_df, loads_df, current_profiles, add_sw=add_sw
    )

    res_rows = []
    for idx, er in elems_df.iterrows():
        grp = str(er.get("Группа", "Раскос"))
        k_target = float(target_k_dict.get(grp, 1.0))
        N_kn = forces_kn[idx]
        i1, i2, L_m, _, prof_info = elem_geom[idx]
        chk = check_element_sp16(
            N_kn, L_m, grp, prof_info, Ry_mpa, gamma_c, brace_mult=brace_mult
        )
        mass_el = prof_info["mass"] * L_m

        A_cm2 = prof_info["A_cm2"]
        i_min = prof_info["i_min"]
        sig_mpa = (abs(N_kn) * 10.0) / A_cm2 if A_cm2 > 0 else 0.0
        N_cap = (A_cm2 * 1e-4) * (Ry_mpa * 1e3) * gamma_c

        calc_str = f"{sig_mpa:.1f} / ({Ry_mpa:.0f}·{gamma_c:.2f}) = {chk['k_str']:.3f}"
        if N_kn < -1e-4:
            calc_stab = f"φ={chk['phi']:.3f}; {abs(N_kn):.1f}/({chk['phi']:.3f}·{N_cap:.1f}) = {chk['k_stab']:.3f}"
        else:
            calc_stab = "Растяжение (не треб.)"

        ref_t = "табл. 32" if N_kn < -1e-4 else "табл. 33"
        calc_lam = f"λ={chk['lam']:.1f} (λx={chk['lam_x']:.1f}; λy={chk['lam_y']:.1f}) / {chk['lam_max']:.1f} ({ref_t}) = {chk['k_lam']:.3f}"

        verdict = "✅ Проходит (≤ 1,0)" if chk["k_max"] <= 1.0 else "❌ Не хватает сортамента (> 1,0)"

        res_rows.append({
            "Стержень": int(er["Стержень"]),
            "Узел 1": int(er["Узел 1"]),
            "Узел 2": int(er["Узел 2"]),
            "Группа": grp,
            "Длина L, м": round(L_m, 2),
            "Усилие N, кН": round(N_kn, 2),
            "Исходный профиль": str(er["Начальный профиль"]),
            "Исх. K_исп": init_k_list[idx],
            "Подобранный профиль": prof_info["name"],
            "A, см²": A_cm2,
            "i_min, см": i_min,
            "Масса, кг": round(mass_el, 1),
            "Напряжение σ = |N|/A, МПа": round(sig_mpa, 1),
            "Прочность: σ/(Ry·γc) ≤ 1 (п. 7.1.1, ф. (5) СП 16)": calc_str,
            "K прочн.": round(chk["k_str"], 3),
            "Устойчивость: |N|/(φ·A·Ry·γc) ≤ 1 (п. 7.1.3, ф. (7), табл. 31 СП 16)": calc_stab,
            "K устойч.": round(chk["k_stab"], 3),
            "Гибкость: λ=(μ·L)/i_min ≤ λ_пред (п. 10.4.1, табл. 32–33 СП 16)": calc_lam,
            "K гибк.": round(chk["k_lam"], 3),
            "Нов. K_исп": round(chk["k_max"], 3),
            "Цель K": round(k_target, 2),
            "Статус": verdict,
            "_i1": i1, "_i2": i2,
        })

    coords = nodes_df[["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
    return pd.DataFrame(res_rows), pd.DataFrame(iter_log), coords, U, sum(init_mass_list)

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
        "Ввести самостоятельно (lef,y, м)": None,
    }
    opt_keys = list(brace_options.keys())

    with b_col1:
        top_brace_lbl = st.selectbox("Раскрепление верхнего пояса из плоскости:", opt_keys, index=0)
        top_custom_m = (
            st.number_input("Расчётная длина верхнего пояса lef,y, м:", 0.5, 60.0, 3.0, 0.5)
            if brace_options[top_brace_lbl] is None
            else None
        )
    with b_col2:
        bot_brace_lbl = st.selectbox("Раскрепление нижнего пояса из плоскости:", opt_keys, index=3)
        bot_custom_m = (
            st.number_input("Расчётная длина нижнего пояса lef,y, м:", 0.5, 60.0, 6.0, 0.5)
            if brace_options[bot_brace_lbl] is None
            else None
        )

    def _avg_chord_len(df_src, grp_name, fallback_m=3.0):
        sub = df_src[df_src["Группа"] == grp_name] if "Группа" in df_src.columns else pd.DataFrame()
        if sub.empty:
            return fallback_m
        nd = st.session_state["opt_nodes"].set_index("Узел")
        lens = []
        for _, er in sub.iterrows():
            u1, u2 = er.get("Узел 1"), er.get("Узел 2")
            if u1 in nd.index and u2 in nd.index:
                p1 = nd.loc[u1, ["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
                p2 = nd.loc[u2, ["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
                d = float(np.linalg.norm(p2 - p1))
                if d > 1e-4:
                    lens.append(d)
        return float(np.mean(lens)) if lens else fallback_m

    top_mu_y = (
        top_custom_m / _avg_chord_len(st.session_state["opt_elems"], "Верхний пояс")
        if top_custom_m is not None
        else brace_options[top_brace_lbl]
    )
    bot_mu_y = (
        bot_custom_m / _avg_chord_len(st.session_state["opt_elems"], "Нижний пояс")
        if bot_custom_m is not None
        else brace_options[bot_brace_lbl]
    )

    brace_mult = {
        "Верхний пояс": top_mu_y,
        "Нижний пояс": bot_mu_y,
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
