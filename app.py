import math
import re
import pandas as pd
from sortament_db import get_full_sortament
from types import SimpleNamespace

def pick_all(profiles, cond, check_fn, sort_key):
    valid = [p for p in profiles if cond(p) and check_fn(p)]
    valid.sort(key=sort_key)
    return valid


def pick_first(profiles, cond, check_fn, sort_key):
    valid = pick_all(profiles, cond, check_fn, sort_key)
    return valid[0] if valid else None


def select_truss_set(profiles, checks, t_min_main=3.0, t_min_sec=2.0):
    widths = sorted({p.b for p in profiles})
    best_set = None
    best_mass = float("inf")

    for B in widths:
        top_candidates = pick_all(
            profiles,
            lambda p: p.b == B and p.t >= t_min_main and (p.b / p.t) <= 30,
            checks["top_chord"],
            lambda p: (p.A, p.t),
        )
        if not top_candidates:
            continue

        for top in top_candidates:
            bot_candidates = pick_all(
                profiles,
                lambda p: p.b == B and t_min_main <= p.t <= top.t,
                checks["bot_chord"],
                lambda p: (p.A, p.t),
            )
            if not bot_candidates:
                continue

            for bot in bot_candidates:
                b_chord_min = min(top.b, bot.b)

                diag_end = pick_first(
                    profiles,
                    lambda p: (
                        0.4 * B <= p.b <= 0.85 * b_chord_min
                        and t_min_main <= p.t <= bot.t
                        and p.A <= bot.A
                    ),
                    checks["diag_end"],
                    lambda p: (p.A, p.b),
                )
                if not diag_end:
                    continue

                support = pick_first(
                    profiles,
                    lambda p: (
                        0.5 * B <= p.b <= 0.9 * b_chord_min
                        and p.t >= diag_end.t
                    ),
                    checks["support_post"],
                    lambda p: (p.A, p.b),
                )
                if not support:
                    continue

                diag_mid = pick_first(
                    profiles,
                    lambda p: (
                        0.4 * B <= p.b <= diag_end.b
                        and t_min_sec <= p.t <= diag_end.t
                        and p.A <= diag_end.A
                    ),
                    checks["diag_mid"],
                    lambda p: (p.A, p.b),
                )
                if not diag_mid:
                    continue

                post = pick_first(
                    profiles,
                    lambda p: (
                        0.4 * B <= p.b <= diag_mid.b
                        and t_min_sec <= p.t <= diag_end.t
                        and p.A <= diag_end.A
                    ),
                    checks["post"],
                    lambda p: (p.A, p.b),
                )
                if not post:
                    continue

                candidate = {
                    "top_chord": top,
                    "bot_chord": bot,
                    "support_post": support,
                    "diag_end": diag_end,
                    "diag_mid": diag_mid,
                    "post": post,
                }
                total_mass = sum(
                    candidate[k].A * checks["total_length"][k]
                    for k in candidate
                )
                if total_mass < best_mass:
                    best_mass = total_mass
                    best_set = candidate

    return best_set


def run_truss_selection(profiles_from_db, check_group, group_lengths):
    wrapped_profiles = [
        SimpleNamespace(b=p["b"], t=p["t"], A=p["A"], raw=p)
        for p in profiles_from_db
    ]

    diag_end_key = (
        "Приопорный раскос"
        if "Приопорный раскос" in group_lengths
        else "Раскос"
    )
    diag_mid_key = (
        "Рядовой раскос"
        if "Рядовой раскос" in group_lengths
        else diag_end_key
    )
    has_split_diags = diag_mid_key != diag_end_key

    checks = {
        "top_chord": lambda p: check_group("Верхний пояс", p.raw),
        "bot_chord": lambda p: check_group("Нижний пояс", p.raw),
        "support_post": lambda p: check_group("Опорная стойка", p.raw),
        "diag_end": lambda p: check_group(diag_end_key, p.raw),
        "diag_mid": lambda p: check_group(diag_mid_key, p.raw),
        "post": lambda p: check_group("Стойка", p.raw),
        "total_length": {
            "top_chord": group_lengths["Верхний пояс"],
            "bot_chord": group_lengths["Нижний пояс"],
            "support_post": group_lengths["Опорная стойка"],
            "diag_end": group_lengths[diag_end_key],
            "diag_mid": group_lengths[diag_mid_key] if has_split_diags else 0.0,
            "post": group_lengths["Стойка"],
        },
    }

    best = select_truss_set(wrapped_profiles, checks)
    if best is None:
        return None

    result = {
        "Верхний пояс": best["top_chord"].raw,
        "Нижний пояс": best["bot_chord"].raw,
        "Опорная стойка": best["support_post"].raw,
        "Стойка": best["post"].raw,
    }
    if has_split_diags:
        result[diag_end_key] = best["diag_end"].raw
        result[diag_mid_key] = best["diag_mid"].raw
    else:
        result["Раскос"] = best["diag_end"].raw

    return result

SORTAMENT = get_full_sortament()

STEEL_PROPS = {
    "С235": {"Ry": 230.0, "Ru": 360.0},
    "С245": {"Ry": 240.0, "Ru": 370.0},
    "С255": {"Ry": 245.0, "Ru": 380.0},
    "С345": {"Ry": 320.0, "Ru": 470.0},
    "С355": {"Ry": 345.0, "Ru": 470.0},
    "С390": {"Ry": 380.0, "Ru": 540.0},
}

MU_DEFAULT = {
    "Нижний пояс": 1.0,
    "Верхний пояс": 1.0,
    "Опорная стойка": 1.0,
    "Стойка": 0.8,
    "Раскос": 1.6,
}


def resolve_profile_geometry(name, raw_vals=None):
    """Извлекает A (см²), i_min (см), b (мм), h (мм), t (мм) из SORTAMENT или размеров трубы."""
    if raw_vals is None:
        raw_vals = SORTAMENT.get(name, None)
    if raw_vals is None:
        for k, v in SORTAMENT.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    if str(sk) in str(name) or f"{k}: {sk}" == str(name):
                        raw_vals = sv
                        break
            elif str(k) == str(name):
                raw_vals = v
            if raw_vals is not None:
                break

    nums = []
    if isinstance(raw_vals, (tuple, list)):
        for x in raw_vals:
            try:
                nums.append(float(x))
            except (ValueError, TypeError):
                pass

    head_txt = str(name).split("(")[0]
    triplet = re.search(
        r"(\d+(?:[.,]\d+)?)\s*[xXхХ×]\s*(\d+(?:[.,]\d+)?)\s*[xXхХ×]\s*(\d+(?:[.,]\d+)?)",
        head_txt,
    )

    if len(nums) >= 2 and nums[0] > 0 and nums[-1] > 0:
        A_cm2 = nums[0]
        i_min = nums[-1]
        if triplet:
            h_mm = float(triplet.group(1).replace(",", "."))
            b_mm = float(triplet.group(2).replace(",", "."))
            t_mm = float(triplet.group(3).replace(",", "."))
        else:
            b_mm = nums[1] if len(nums) >= 3 else 100.0
            h_mm = nums[2] if len(nums) >= 4 else b_mm
            t_mm = max(2.0, (A_cm2 * 100.0) / max(1.0, 2.0 * (b_mm + h_mm)))
        return A_cm2, i_min, b_mm, h_mm, t_mm


    if triplet:
        h_mm = float(triplet.group(1).replace(",", "."))
        b_mm = float(triplet.group(2).replace(",", "."))
        t_mm = float(triplet.group(3).replace(",", "."))
        b_in = max(0.0, b_mm - 2.0 * t_mm)
        h_in = max(0.0, h_mm - 2.0 * t_mm)
        A_cm2 = (b_mm * h_mm - b_in * h_in) / 100.0
        ix_cm4 = (b_mm * (h_mm ** 3) - b_in * (h_in ** 3)) / 120000.0
        iy_cm4 = (h_mm * (b_mm ** 3) - h_in * (b_in ** 3)) / 120000.0
        i_min = math.sqrt(min(ix_cm4, iy_cm4) / max(1e-6, A_cm2))
        return A_cm2, i_min, b_mm, h_mm, t_mm

    return 0.0, 0.0, 0.0, 0.0, 0.0


def build_catalog_list():
    """Разбирает SORTAMENT и сортирует профили по возрастанию площади."""
    items = []

    def parse_entry(name, vals):
        if isinstance(vals, dict):
            for sub_name, sub_vals in vals.items():
                parse_entry(f"{name}: {sub_name}", sub_vals)
            return
        A_cm2, i_min, b_mm, h_mm, t_mm = resolve_profile_geometry(name, vals)
        if A_cm2 > 0 and i_min > 0:
            items.append({
                "name": str(name),
                "A_cm2": A_cm2,
                "b_mm": b_mm,
                "h_mm": h_mm,
                "t_mm": t_mm,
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
    """Строго изолирует каждый тип сечений по заголовку названия до скобки (A=...)."""
    if type_filter == "Все профили из базы":
        return CATALOG_ITEMS

    def head(name):
        txt = str(name).split("(")[0].lower()
        if ":" in txt:
            txt = txt.split(":", 1)[1]
        return txt.strip()

    def is_solid(name):
        h = head(name)
        return ("2591" in name or "2590" in name or "полоса" in h) and "труба" not in h

    def is_sq_pipe(name):
        h = head(name)
        return "труба" in h and ("кв." in h or "кв " in h or "квадрат" in h or "8639" in name)

    def is_rect_pipe(name):
        h = head(name)
        return "труба" in h and ("пр." in h or "пр " in h or "прям" in h or "8645" in name)

    def is_round_pipe(name):
        h = head(name)
        return (
            "труба" in h
            and not is_sq_pipe(name)
            and not is_rect_pipe(name)
            and (
                "кр." in h
                or "кр " in h
                or "круг" in h
                or "ø" in h
                or "10704" in name
                or "8732" in name
                or "3262" in name
                or "32931" in name
            )
        )

    def is_any_pipe(name):
        return "труба" in head(name) or is_sq_pipe(name) or is_rect_pipe(name) or is_round_pipe(name)

    def is_double_angle(name):
        h = head(name)
        return not is_any_pipe(name) and (
            h.startswith("2l") or " 2l" in h or "спарен" in h or "парн" in h or "тавр" in h
        )

    def is_single_angle(name):
        h = head(name)
        return (
            not is_any_pipe(name)
            and not is_double_angle(name)
            and (h.startswith("l") or "уголок" in h or "8509" in name or "8510" in name)
        )

    def is_ibeam(name):
        h = head(name)
        return (
            not is_any_pipe(name)
            and not is_double_angle(name)
            and not is_single_angle(name)
            and ("двут" in h or "57837" in name or "8239" in name or "26020" in name)
        )

    def is_channel(name):
        h = head(name)
        return (
            not is_any_pipe(name)
            and not is_double_angle(name)
            and not is_single_angle(name)
            and not is_ibeam(name)
            and ("швел" in h or "8240" in name or "8278" in name)
        )

    predicates = {
        "Трубы квадратные (со стенкой": lambda n: not is_solid(n) and is_sq_pipe(n),
        "Трубы прямоугольные (со стенкой": lambda n: not is_solid(n) and is_rect_pipe(n),
        "Трубы круглые (со стенкой": lambda n: not is_solid(n) and is_round_pipe(n),
        "Квадрат сплошной": lambda n: not is_any_pipe(n) and ("2591" in n or "кв." in head(n) or "квадрат" in head(n)),
        "Круг сплошной": lambda n: not is_any_pipe(n) and ("2590" in n or "кр." in head(n) or "круг" in head(n)),
        "Уголки парные тавром (2L)": is_double_angle,
        "Уголки равнополочные (ГОСТ 8509)": is_single_angle,
        "Двутавры (ГОСТ Р 57837 / 8239)": is_ibeam,
        "Швеллеры (ГОСТ 8240)": is_channel,
    }

    for prefix, fn in predicates.items():
        if prefix in type_filter:
            res = [it for it in CATALOG_ITEMS if fn(it["name"])]
            return res if res else CATALOG_ITEMS

    return CATALOG_ITEMS


def get_default_truss():
    """Стартовая ферма (20 узлов, 43 стержня, L = 18 м) с узлами пересечения раскосов."""
    nodes = []
    for i in range(7):
        nodes.append({
            "Узел": i,
            "X, м": i * 3.0,
            "Y, м": 0.0,
            "Z, м": 0.0,
            "Опора X": (i == 0),
            "Опора Y": True,
            "Опора Z": (i in (0, 6)),
        })
    for i in range(7):
        nodes.append({
            "Узел": 7 + i,
            "X, м": i * 3.0,
            "Y, м": 0.0,
            "Z, м": 3.0,
            "Опора X": False,
            "Опора Y": True,
            "Опора Z": False,
        })
    for i in range(6):
        nodes.append({
            "Узел": 14 + i,
            "X, м": i * 3.0 + 1.5,
            "Y, м": 0.0,
            "Z, м": 1.5,
            "Опора X": False,
            "Опора Y": True,
            "Опора Z": False,
        })

    sq_list = filter_catalog_by_type("Трубы квадратные (со стенкой, ГОСТ 30245 / 8639)")
    default_prof = (
        sq_list[len(sq_list) // 3]["name"]
        if sq_list
        else (CATALOG_ITEMS[0]["name"] if CATALOG_ITEMS else "")
    )
    pairs = [
        (0, 1, "Нижний пояс"), (1, 2, "Нижний пояс"), (2, 3, "Нижний пояс"),
        (3, 4, "Нижний пояс"), (4, 5, "Нижний пояс"), (5, 6, "Нижний пояс"),
        (7, 8, "Верхний пояс"), (8, 9, "Верхний пояс"), (9, 10, "Верхний пояс"),
        (10, 11, "Верхний пояс"), (11, 12, "Верхний пояс"), (12, 13, "Верхний пояс"),
        (0, 7, "Опорная стойка"), (1, 8, "Стойка"), (2, 9, "Стойка"),
        (3, 10, "Стойка"), (4, 11, "Стойка"), (5, 12, "Стойка"), (6, 13, "Опорная стойка"),
    ]
    for i in range(6):
        c_node = 14 + i
        pairs.extend([
            (i, c_node, "Раскос"),
            (c_node, 8 + i, "Раскос"),
            (1 + i, c_node, "Раскос"),
            (c_node, 7 + i, "Раскос"),
        ])

    elems = [
        {"Стержень": idx + 1, "Узел 1": u1, "Узел 2": u2, "Группа": grp, "Начальный профиль": default_prof}
        for idx, (u1, u2, grp) in enumerate(pairs)
    ]
    loads = [
        {"Загружение": "L3", "Узел": 8, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -9.8},
        {"Загружение": "L3", "Узел": 9, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -9.8},
        {"Загружение": "L3", "Узел": 10, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -9.8},
        {"Загружение": "L3", "Узел": 11, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -9.8},
        {"Загружение": "L3", "Узел": 12, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -9.8},
        {"Загружение": "L1", "Узел": 1, "Fx, кН": 0.0, "Fy, кН": 0.0, "Fz, кН": -98.0},
        {"Загружение": "L2", "Узел": 1, "Fx, кН": -49.0, "Fy, кН": 0.0, "Fz, кН": 0.0},
    ]
    return pd.DataFrame(nodes), pd.DataFrame(elems), pd.DataFrame(loads)
import numpy as np


def solve_truss_fem(nodes_df, elems_df, loads_df, profiles_list, E_mpa=206000.0, add_sw=False):
    """Статический МКЭ-расчёт фермы для одного загружения."""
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


def compute_combo_states(nodes_df, elems_df, loads_df, profiles_list, rsu_df, add_sw=False):
    """Считает загружения L1, L2, L3 и собирает комбинации из таблицы РСУ."""
    ldf = loads_df.copy()
    if "Загружение" not in ldf.columns:
        ldf["Загружение"] = "L1"
    ldf["Загружение"] = ldf["Загружение"].astype(str).str.strip()

    case_u = {}
    case_f = {}
    elem_geom_ref = None
    for cname, sw_flag in [("L1", add_sw), ("L2", False), ("L3", False)]:
        sub_l = ldf[ldf["Загружение"] == cname]
        u_vec, f_vec, eg = solve_truss_fem(nodes_df, elems_df, sub_l, profiles_list, add_sw=sw_flag)
        case_u[cname] = u_vec
        case_f[cname] = f_vec
        if elem_geom_ref is None:
            elem_geom_ref = eg

    combos = []
    n_el = len(elems_df)
    for _, rr in rsu_df.dropna(subset=["Сочетание"]).iterrows():
        label = str(rr["Сочетание"]).strip()
        if not label:
            continue
        k1 = float(rr.get("k_L1", 0.0) or 0.0)
        k2 = float(rr.get("k_L2", 0.0) or 0.0)
        k3 = float(rr.get("k_L3", 0.0) or 0.0)
        f_comb = [
            k1 * case_f["L1"][i] + k2 * case_f["L2"][i] + k3 * case_f["L3"][i]
            for i in range(n_el)
        ]
        u_comb = k1 * case_u["L1"] + k2 * case_u["L2"] + k3 * case_u["L3"]
        combos.append((label, rr, f_comb, u_comb))

    if not combos:
        combos.append(("L1", {}, case_f["L1"], case_u["L1"]))

    return combos, elem_geom_ref
import math



def calc_phi_sp16(lam, Ry_mpa, E_mpa=206000.0, alpha_crv=0.03, beta_crv=0.06):
    """Коэффициент продольного изгиба phi по табл. 7 СП 16.13330.2017."""
    if lam <= 1e-6:
        return 1.0
    lam_bar = lam * math.sqrt(Ry_mpa / E_mpa)
    if lam_bar <= 0.4:
        return 1.0
    delta = 9.87 * (1.0 - alpha_crv + beta_crv * lam_bar) + lam_bar ** 2
    phi = 0.5 * (delta - math.sqrt(max(0.0, delta ** 2 - 39.48 * (lam_bar ** 2)))) / (lam_bar ** 2)
    return min(1.0, max(0.05, phi))


def get_lambda_max(group, N_kn, alpha_k=1.0):
    """Предельная гибкость по табл. 32 и 33 СП 16.13330.2017."""
    alpha = max(0.5, min(1.0, alpha_k))
    if N_kn < -1e-4 or group == "Стойка":
        if "пояс" in group.lower() or "опор" in group.lower():
            return 180.0 - 60.0 * alpha
        return 210.0 - 60.0 * alpha
    if "пояс" in group.lower() or "опор" in group.lower():
        return 250.0
    return 350.0


def check_element_sp16(
    N_kn,
    L_m,
    group,
    prof_info,
    Ry_mpa,
    gamma_c,
    Ru_mpa=370.0,
    kn_net=1.0,
    mux_chord=1.0,
    alpha_crv=0.03,
    beta_crv=0.06,
    E_mpa=206000.0,
    brace_mult=None,
):
    """Все изначальные проверки СП 16.13330.2017 и 8 проверок диаграммы факторов SCAD."""
    A_cm2 = float(prof_info["A_cm2"])
    i_min = float(prof_info["i_min"])
    b_mm = float(prof_info.get("b_mm", 0.0))
    h_mm = float(prof_info.get("h_mm", 0.0))
    t_mm = float(prof_info.get("t_mm", 0.0))
    if A_cm2 <= 0 or i_min <= 0:
        A_cm2, i_min, b_mm, h_mm, t_mm = resolve_profile_geometry(prof_info.get("name", ""))
        A_cm2 = max(1e-3, A_cm2)
        i_min = max(1e-3, i_min)

    An_cm2 = A_cm2 * kn_net
    gamma_u = 1.30

    if group == "Раскос":
        mu_x = 1.6
        mu_y = 2.0
    elif group == "Стойка":
        mu_x = 0.8
        mu_y = brace_mult.get(group, 0.8) if brace_mult else 0.8
    else:
        mu_x = mux_chord
        mu_y = brace_mult.get(group, mux_chord) if brace_mult else mux_chord

    lefx_cm = mu_x * L_m * 100.0
    lefy_cm = mu_y * L_m * 100.0
    lam_x = lefx_cm / i_min
    lam_y = lefy_cm / i_min
    lam = max(lam_x, lam_y)

    N_limit_str = (An_cm2 * 1e-4) * (Ry_mpa * 1e3) * gamma_c
    k_str = abs(N_kn) / N_limit_str if N_limit_str > 0 else 999.0

    if N_kn > 1e-4:
        N_limit_u = (An_cm2 * 1e-4) * (Ru_mpa * 1e3) * gamma_c / gamma_u
        k_str_u = N_kn / N_limit_u if N_limit_u > 0 else 999.0
    else:
        N_limit_u = 0.0
        k_str_u = 0.0

    k_nm = k_str

    N_limit_gross = (A_cm2 * 1e-4) * (Ry_mpa * 1e3) * gamma_c
    if N_kn < -1e-4:
        phi_x = calc_phi_sp16(lam_x, Ry_mpa, E_mpa, alpha_crv, beta_crv)
        phi_y = calc_phi_sp16(lam_y, Ry_mpa, E_mpa, alpha_crv, beta_crv)
        phi = min(phi_x, phi_y)
        k_stab_x = abs(N_kn) / (phi_x * N_limit_gross) if (phi_x * N_limit_gross) > 0 else 999.0
        k_stab_y = abs(N_kn) / (phi_y * N_limit_gross) if (phi_y * N_limit_gross) > 0 else 999.0
        k_stab = max(k_stab_x, k_stab_y)
    else:
        phi_x = 1.0
        phi_y = 1.0
        phi = 1.0
        k_stab_x = 0.0
        k_stab_y = 0.0
        k_stab = 0.0

    alpha_k = max(0.5, min(1.0, max(k_str, k_stab)))
    lam_max = get_lambda_max(group, N_kn, alpha_k)
    k_lam = lam / lam_max if lam_max > 0 else 999.0
    k_lam_x = lam_x / lam_max if lam_max > 0 else 999.0
    k_lam_y = lam_y / lam_max if lam_max > 0 else 999.0

    if N_kn < -1e-4:
        h_real = h_mm if h_mm > 0 else 100.0
        b_real = b_mm if b_mm > 0 else 100.0
        t_real = t_mm if t_mm > 0 else max(2.0, (A_cm2 * 100.0) / max(1.0, 2.0 * (b_real + h_real)))

        if t_real <= 6.0:
            r_bend = 2.0 * t_real
        elif t_real <= 10.0:
            r_bend = 2.5 * t_real
        else:
            r_bend = 3.0 * t_real

        h_ef_w = max(1.0, h_real - 2.0 * r_bend)
        b_ef_f = max(1.0, b_real - 2.0 * r_bend)
        sqrt_ry_e = math.sqrt(Ry_mpa / E_mpa)
        lam_bar_col = lam * sqrt_ry_e

        if lam_bar_col <= 0.8:
            lam_uw = 1.0 + 0.20 * lam_bar_col
        elif lam_bar_col <= 4.0:
            lam_uw = 1.2 + 0.35 * lam_bar_col
        else:
            lam_uw = 2.6
        lam_uf = lam_uw

        lam_w = (h_ef_w / t_real) * sqrt_ry_e
        lam_f = (b_ef_f / t_real) * sqrt_ry_e
        k_loc_w = lam_w / lam_uw
        k_loc_f = lam_f / lam_uf
    else:
        lam_w = 0.0
        lam_uw = 0.0
        lam_f = 0.0
        lam_uf = 0.0
        k_loc_w = 0.0
        k_loc_f = 0.0

    k_loc = max(k_loc_w, k_loc_f)
    k_max = max(k_str, k_str_u, k_nm, k_stab, k_lam, k_loc)
    return {
        "k_str": k_str,
        "k_str_u": k_str_u,
        "k_nm": k_nm,
        "k_stab": k_stab,
        "k_stab_x": k_stab_x,
        "k_stab_y": k_stab_y,
        "k_lam": k_lam,
        "k_lam_x": k_lam_x,
        "k_lam_y": k_lam_y,
        "k_loc": k_loc,
        "k_loc_w": k_loc_w,
        "k_loc_f": k_loc_f,
        "lam_w": lam_w,
        "lam_uw": lam_uw,
        "lam_f": lam_f,
        "lam_uf": lam_uf,
        "k_max": k_max,
        "lam": lam,
        "lam_x": lam_x,
        "lam_y": lam_y,
        "lefx_cm": lefx_cm,
        "lefy_cm": lefy_cm,
        "lam_max": lam_max,
        "phi": phi,
        "phi_x": phi_x,
        "phi_y": phi_y,
        "N_limit_str": N_limit_str,
        "N_limit_u": N_limit_u,
        "N_limit_gross": N_limit_gross,
        "mu_y": mu_y,
    }


def evaluate_element_across_rsu(
    elem_idx,
    L_m,
    grp,
    prof_info,
    Ry_mpa,
    Ru_mpa,
    gamma_c,
    kn_net,
    mux_chord,
    alpha_crv,
    beta_crv,
    brace_mult,
    combos,
):
    """Выбирает наихудшие K_исп по каждой группе проверок среди отмеченных сочетаний РСУ."""
    best = {key: (-1.0, "—", 0.0, None) for key in ("str", "stab", "lam", "loc")}

    for cname, rr, f_comb, _ in combos:
        N_kn = f_comb[elem_idx]
        chk = check_element_sp16(
            N_kn,
            L_m,
            grp,
            prof_info,
            Ry_mpa,
            gamma_c,
            Ru_mpa=Ru_mpa,
            kn_net=kn_net,
            mux_chord=mux_chord,
            alpha_crv=alpha_crv,
            beta_crv=beta_crv,
            brace_mult=brace_mult,
        )
        if bool(rr.get("Прочность и N+M (пп. 7.1.1, 9.1.1)", True)):
            k_g = max(chk["k_str"], chk["k_str_u"], chk["k_nm"])
            if k_g >= best["str"][0]:
                best["str"] = (k_g, cname, N_kn, chk)
        if bool(rr.get("Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)", True)):
            if chk["k_stab"] >= best["stab"][0]:
                best["stab"] = (chk["k_stab"], cname, N_kn, chk)
        if bool(rr.get("Гибкость (п. 10.4.1)", True)):
            if chk["k_lam"] >= best["lam"][0]:
                best["lam"] = (chk["k_lam"], cname, N_kn, chk)
        if bool(rr.get("Местная уст. стенки/полки (п. 7.3)", True)):
            if chk["k_loc"] >= best["loc"][0]:
                best["loc"] = (chk["k_loc"], cname, N_kn, chk)

    k_gov = 0.0
    gov_combo = "—"
    gov_N = combos[0][2][elem_idx]
    gov_chk = check_element_sp16(
        gov_N,
        L_m,
        grp,
        prof_info,
        Ry_mpa,
        gamma_c,
        Ru_mpa=Ru_mpa,
        kn_net=kn_net,
        mux_chord=mux_chord,
        alpha_crv=alpha_crv,
        beta_crv=beta_crv,
        brace_mult=brace_mult,
    )
    for key in ("str", "stab", "lam", "loc"):
        val, cname, n_c, chk_c = best[key]
        if chk_c is None:
            best[key] = (0.0, "выкл.", gov_N, gov_chk)
        elif val >= k_gov:
            k_gov = val
            gov_combo = cname
            gov_N = n_c
            gov_chk = chk_c

    return k_gov, gov_combo, gov_N, gov_chk, best
from types import SimpleNamespace
import pandas as pd



def select_truss_set(wrapped_profiles, checks):
    """Фиксирует пояса с максимальным K_исп (ближайшим к 1.0), затем подбирает решётку под их ширину."""
    ordered = sorted(wrapped_profiles, key=lambda p: (p.A, -p.t, p.b))

    passing_top = [p for p in ordered if checks["top_chord"](p)]
    passing_bot = [p for p in ordered if checks["bot_chord"](p)]
    passing_sup = [p for p in ordered if checks["support_post"](p)]
    passing_de = [p for p in ordered if checks["diag_end"](p)]
    passing_dm = [p for p in ordered if checks["diag_mid"](p)]
    passing_post = [p for p in ordered if checks["post"](p)]

    if not (passing_top and passing_bot and passing_sup and passing_de and passing_dm and passing_post):
        return None

    # Для решётки сортируем сначала по меньшей ширине, затем по большей толщине стенки (толстостенные трубы)
    brace_by_mass = sorted(wrapped_profiles, key=lambda p: (p.A, p.b, p.t))
    b_sup = [p for p in brace_by_mass if checks["support_post"](p)]
    b_de = [p for p in brace_by_mass if checks["diag_end"](p)]
    b_dm = [p for p in brace_by_mass if checks["diag_mid"](p)]
    b_post = [p for p in brace_by_mass if checks["post"](p)]

    for top_p in passing_top:
        for bot_p in passing_bot:
            if bot_p.b > top_p.b + 1e-6:
                continue

            max_brace_b = min(top_p.b, bot_p.b)
            max_brace_t = min(top_p.t, bot_p.t)
            sup_p = next(
                (
                    p for p in b_sup
                    if p.b < max_brace_b - 1e-6
                    and p.t <= max_brace_t + 1e-6
                    and p.raw["name"] not in (top_p.raw["name"], bot_p.raw["name"])
                ),
                None,
            )
            diag_end_p = next(
                (
                    p for p in b_de
                    if p.b < max_brace_b - 1e-6
                    and p.t <= max_brace_t + 1e-6
                    and p.raw["name"] not in (top_p.raw["name"], bot_p.raw["name"])
                ),
                None,
            )
            diag_mid_p = next(
                (
                    p for p in b_dm
                    if p.b < max_brace_b - 1e-6
                    and p.t <= max_brace_t + 1e-6
                    and p.raw["name"] not in (top_p.raw["name"], bot_p.raw["name"])
                ),
                None,
            )
            post_p = next(
                (
                    p for p in b_post
                    if p.b < max_brace_b - 1e-6
                    and p.t <= max_brace_t + 1e-6
                    and p.raw["name"] not in (top_p.raw["name"], bot_p.raw["name"])
                ),
                None,
            )
            if None in (sup_p, diag_end_p, diag_mid_p, post_p):
                continue


            return {
                "top_chord": top_p,
                "bot_chord": bot_p,
                "support_post": sup_p,
                "diag_end": diag_end_p,
                "diag_mid": diag_mid_p,
                "post": post_p,
            }

    return None



def optimize_truss_sections(
    nodes_df,
    elems_df,
    loads_df,
    rsu_df,
    target_k_dict,
    allowed_catalog,
    Ry_mpa=240.0,
    Ru_mpa=370.0,
    gamma_c=1.0,
    kn_net=1.0,
    mux_chord=1.0,
    alpha_crv=0.03,
    beta_crv=0.06,
    unify_by_group=True,
    add_sw=False,
    brace_mult=None,
    max_outer_iter=15,
):
    """Итерационный подбор минимальных сечений под K_исп <= 1.0 с согласованием ширины граней."""
    nodes_df = pd.DataFrame(nodes_df).dropna(subset=["Узел", "X, м", "Y, м", "Z, м"]).reset_index(drop=True)
    elems_df = pd.DataFrame(elems_df).dropna(subset=["Узел 1", "Узел 2"]).reset_index(drop=True)
    loads_df = pd.DataFrame(loads_df).dropna(subset=["Узел"]).fillna(0.0).reset_index(drop=True)

    current_profiles = elems_df["Начальный профиль"].tolist()
    iter_log = []
    set_found = True

    init_combos, init_geom = compute_combo_states(
        nodes_df, elems_df, loads_df, current_profiles, rsu_df, add_sw=add_sw
    )
    init_k_list = []
    init_mass_list = []
    for idx, er in elems_df.iterrows():
        grp = str(er.get("Группа", "Раскос"))
        prof_init = init_geom[idx][4]
        k_init, _, _, _, _ = evaluate_element_across_rsu(
            idx,
            init_geom[idx][2],
            grp,
            prof_init,
            Ry_mpa,
            Ru_mpa,
            gamma_c,
            kn_net,
            mux_chord,
            alpha_crv,
            beta_crv,
            brace_mult,
            init_combos,
        )
        init_k_list.append(round(k_init, 3))
        init_mass_list.append(prof_init["mass"] * init_geom[idx][2])

    for outer_it in range(1, max_outer_iter + 1):
        combos, elem_geom = compute_combo_states(
            nodes_df, elems_df, loads_df, current_profiles, rsu_df, add_sw=add_sw
        )

        picked_profiles = []
        for idx, er in elems_df.iterrows():
            grp = str(er.get("Группа", "Раскос"))
            k_target = float(target_k_dict.get(grp, 1.0))
            L_m = elem_geom[idx][2]

            chosen = allowed_catalog[-1]["name"]
            for cand in allowed_catalog:
                k_cand, _, _, _, _ = evaluate_element_across_rsu(
                    idx,
                    L_m,
                    grp,
                    cand,
                    Ry_mpa,
                    Ru_mpa,
                    gamma_c,
                    kn_net,
                    mux_chord,
                    alpha_crv,
                    beta_crv,
                    brace_mult,
                    combos,
                )
                if k_cand <= k_target:
                    chosen = cand["name"]
                    break
            picked_profiles.append(chosen)

        if unify_by_group:
            group_indices = {}
            group_lengths = {
                "Верхний пояс": 0.0,
                "Нижний пояс": 0.0,
                "Опорная стойка": 0.0,
                "Раскос": 0.0,
                "Стойка": 0.0,
            }
            for idx, er in elems_df.iterrows():
                grp = str(er.get("Группа", "Раскос"))
                group_indices.setdefault(grp, []).append(idx)
                if grp in group_lengths:
                    group_lengths[grp] += float(elem_geom[idx][2])

            def check_group(grp_name, cand_dict):
                idxs = group_indices.get(grp_name, [])
                if not idxs:
                    return True
                k_target = float(target_k_dict.get(grp_name, 1.0))
                for idx in idxs:
                    k_cand, _, _, _, _ = evaluate_element_across_rsu(
                        idx,
                        elem_geom[idx][2],
                        grp_name,
                        cand_dict,
                        Ry_mpa,
                        Ru_mpa,
                        gamma_c,
                        kn_net,
                        mux_chord,
                        alpha_crv,
                        beta_crv,
                        brace_mult,
                        combos,
                    )
                    if k_cand > k_target:
                        return False
                return True

            wrapped_profiles = [
                SimpleNamespace(b=float(p["b_mm"]), t=float(p["t_mm"]), A=float(p["A_cm2"]), raw=p)
                for p in allowed_catalog
            ]
            checks = {
                "top_chord": lambda p: check_group("Верхний пояс", p.raw),
                "bot_chord": lambda p: check_group("Нижний пояс", p.raw),
                "support_post": lambda p: check_group("Опорная стойка", p.raw),
                "diag_end": lambda p: check_group("Раскос", p.raw),
                "diag_mid": lambda p: check_group("Раскос", p.raw),
                "post": lambda p: check_group("Стойка", p.raw),
                "total_length": {
                    "top_chord": group_lengths["Верхний пояс"],
                    "bot_chord": group_lengths["Нижний пояс"],
                    "support_post": group_lengths["Опорная стойка"],
                    "diag_end": group_lengths["Раскос"],
                    "diag_mid": 0.0,
                    "post": group_lengths["Стойка"],
                },
            }
            best = select_truss_set(wrapped_profiles, checks)
            if best is None:
                set_found = False
                group_max_prof = {}
                for idx, er in elems_df.iterrows():
                    grp = str(er.get("Группа", "Раскос"))
                    cand_info = CATALOG_MAP[picked_profiles[idx]]
                    if grp not in group_max_prof or cand_info["A_cm2"] > CATALOG_MAP[group_max_prof[grp]]["A_cm2"]:
                        group_max_prof[grp] = picked_profiles[idx]
                picked_profiles = [group_max_prof[str(er.get("Группа", "Раскос"))] for _, er in elems_df.iterrows()]
            else:
                set_found = True
                selected_by_group = {
                    "Верхний пояс": best["top_chord"].raw["name"],
                    "Нижний пояс": best["bot_chord"].raw["name"],
                    "Опорная стойка": best["support_post"].raw["name"],
                    "Раскос": best["diag_end"].raw["name"],
                    "Стойка": best["post"].raw["name"],
                }
                for idx, er in elems_df.iterrows():
                    grp = str(er.get("Группа", "Раскос"))
                    if grp in selected_by_group:
                        picked_profiles[idx] = selected_by_group[grp]
        else:
            top_idxs = [i for i, er in elems_df.iterrows() if str(er.get("Группа", "")) == "Верхний пояс"]
            diag_idxs = [i for i, er in elems_df.iterrows() if str(er.get("Группа", "")) == "Раскос"]
            if top_idxs and diag_idxs:
                max_diag_info = max(
                    (CATALOG_MAP[picked_profiles[i]] for i in diag_idxs),
                    key=lambda x: (x["b_mm"], x["A_cm2"]),
                )
                bigger_tops = [
                    c["name"]
                    for c in allowed_catalog
                    if c["b_mm"] > max_diag_info["b_mm"] and c["A_cm2"] > max_diag_info["A_cm2"]
                ]
                if bigger_tops:
                    for i in top_idxs:
                        cur_top = CATALOG_MAP[picked_profiles[i]]
                        if cur_top["b_mm"] <= max_diag_info["b_mm"] or cur_top["name"] == max_diag_info["name"]:
                            picked_profiles[i] = bigger_tops[0]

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

    combos, elem_geom = compute_combo_states(
        nodes_df, elems_df, loads_df, current_profiles, rsu_df, add_sw=add_sw
    )
    U_env = max((c[3] for c in combos), key=lambda u: float(abs(u.reshape((-1, 3))[:, 2]).max()))

    res_rows = []
    for idx, er in elems_df.iterrows():
        grp = str(er.get("Группа", "Раскос"))
        k_target = float(target_k_dict.get(grp, 1.0))
        i1, i2, L_m, _, prof_info = elem_geom[idx]
        k_gov, gov_combo, N_kn, _, best_rsu = evaluate_element_across_rsu(
            idx,
            L_m,
            grp,
            prof_info,
            Ry_mpa,
            Ru_mpa,
            gamma_c,
            kn_net,
            mux_chord,
            alpha_crv,
            beta_crv,
            brace_mult,
            combos,
        )
        mass_el = prof_info["mass"] * L_m
        A_cm2 = prof_info["A_cm2"]
        i_min = prof_info["i_min"]

        _, c_str, n_str, chk_str = best_rsu["str"]
        _, c_stab, n_stab, chk_stab = best_rsu["stab"]
        _, c_lam, _, chk_lam = best_rsu["lam"]
        _, c_loc, n_loc, chk_loc = best_rsu["loc"]

        sig_mpa = (abs(n_str) * 10.0) / (A_cm2 * kn_net) if (A_cm2 * kn_net) > 0 else 0.0
        calc_str = f"{sig_mpa:.1f} / ({Ry_mpa:.0f}·{gamma_c:.2f}) = {chk_str['k_str']:.3f} [{c_str}]"
        calc_str_u = (
            f"N·γu/(An·Ru·γc) = {n_str:.1f}/{chk_str['N_limit_u']:.1f} = {chk_str['k_str_u']:.3f} [{c_str}]"
            if n_str > 1e-4
            else "Сжатие (не треб.)"
        )
        calc_nm = f"{chk_str['k_str']:.3f} + 0.000 + 0.000 (Mx=0, My=0) = {chk_str['k_nm']:.3f} [{c_str}]"

        if n_stab < -1e-4:
            calc_stab = (
                f"φ={chk_stab['phi']:.3f}; {abs(n_stab):.1f}/"
                f"({chk_stab['phi']:.3f}·{chk_stab['N_limit_gross']:.1f}) = {chk_stab['k_stab']:.3f} [{c_stab}]"
            )
            calc_stab_x = (
                f"φx={chk_stab['phi_x']:.3f}; {abs(n_stab):.1f}/"
                f"({chk_stab['phi_x']:.3f}·{chk_stab['N_limit_gross']:.1f}) = {chk_stab['k_stab_x']:.3f} [{c_stab}]"
            )
            calc_stab_y = (
                f"φy={chk_stab['phi_y']:.3f}; {abs(n_stab):.1f}/"
                f"({chk_stab['phi_y']:.3f}·{chk_stab['N_limit_gross']:.1f}) = {chk_stab['k_stab_y']:.3f} [{c_stab}]"
            )
        else:
            calc_stab = "Растяжение (не треб.)"
            calc_stab_x = "Растяжение (не треб.)"
            calc_stab_y = "Растяжение (не треб.)"

        if n_loc < -1e-4:
            calc_loc = f"λ̄w={chk_loc['lam_w']:.2f} / λ̄uw={chk_loc['lam_uw']:.2f} = {chk_loc['k_loc']:.3f} [{c_loc}]"
            calc_loc_w = f"λ̄w={chk_loc['lam_w']:.2f} / λ̄uw={chk_loc['lam_uw']:.2f} = {chk_loc['k_loc_w']:.3f} [{c_loc}]"
            calc_loc_f = f"λ̄f={chk_loc['lam_f']:.2f} / λ̄uf={chk_loc['lam_uf']:.2f} = {chk_loc['k_loc_f']:.3f} [{c_loc}]"
        else:
            calc_loc = "Растяжение (не треб.)"
            calc_loc_w = "Растяжение (не треб.)"
            calc_loc_f = "Растяжение (не треб.)"

        ref_t = "табл. 32" if chk_lam["k_stab"] > 0 or grp == "Стойка" else "табл. 33"
        calc_lam = (
            f"λ={chk_lam['lam']:.1f} (λx={chk_lam['lam_x']:.1f}; λy={chk_lam['lam_y']:.1f}) / "
            f"{chk_lam['lam_max']:.1f} ({ref_t}) = {chk_lam['k_lam']:.3f} [{c_lam}]"
        )
        calc_lam_x = (
            f"λx={chk_lam['lefx_cm']:.0f}/{i_min:.2f}={chk_lam['lam_x']:.1f} / "
            f"{chk_lam['lam_max']:.1f} ({ref_t}) = {chk_lam['k_lam_x']:.3f} [{c_lam}]"
        )
        calc_lam_y = (
            f"λy={chk_lam['lefy_cm']:.0f}/{i_min:.2f}={chk_lam['lam_y']:.1f} / "
            f"{chk_lam['lam_max']:.1f} ({ref_t}) = {chk_lam['k_lam_y']:.3f} [{c_lam}]"
        )

        verdict = (
            f"✅ Проходит (≤ 1,0) [{gov_combo}]"
            if k_gov <= 1.0
            else f"❌ Не хватает сортамента (> 1,0) [{gov_combo}]"
        )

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
            "A, см²": round(A_cm2, 2),
            "i_min, см": round(i_min, 2),
            "Масса, кг": round(mass_el, 1),
            "Напряжение σ = |N|/An, МПа": round(sig_mpa, 1),
            "Прочность: σ/(Ry·γc) ≤ 1 (п. 7.1.1, ф. (5) СП 16)": calc_str,
            "K прочн.": round(chk_str["k_str"], 3),
            "Расчёт по Ru (п. 7.1.2, ф. (6) СП 16)": calc_str_u,
            "K_исп по Ru (п. 7.1.2)": round(chk_str["k_str_u"], 3),
            "Устойчивость: |N|/(φ·A·Ry·γc) ≤ 1 (п. 7.1.3, ф. (7), табл. 31 СП 16)": calc_stab,
            "K устойч.": round(chk_stab["k_stab"], 3),
            "Гибкость: λ=(μ·L)/i_min ≤ λ_пред (п. 10.4.1, табл. 32–33 СП 16)": calc_lam,
            "K гибк.": round(chk_lam["k_lam"], 3),
            "Местная уст. стенки (п. 7.3.1–7.3.6 СП 16)": calc_loc,
            "K_исп мест. уст. (п. 7.3)": round(chk_loc["k_loc"], 3),
            "Прочность при совместном действии N и M без учета пластики (п. 9.1.1)": calc_nm,
            "K_исп (п. 9.1.1)": round(chk_str["k_nm"], 3),
            "Устойчивость при сжатии в плоскости XOY (XOU) (пп. 7.1.3, 7.2.2)": calc_stab_x,
            "K_исп XOY (пп. 7.1.3, 7.2.2)": round(chk_stab["k_stab_x"], 3),
            "Устойчивость при сжатии в плоскости XOZ (XOV) (пп. 7.1.3, 7.2.2)": calc_stab_y,
            "K_исп XOZ (пп. 7.1.3, 7.2.2)": round(chk_stab["k_stab_y"], 3),
            "Предельная гибкость в плоскости XOY (п. 10.4.1)": calc_lam_x,
            "K_исп гибк. XOY (п. 10.4.1)": round(chk_lam["k_lam_x"], 3),
            "Предельная гибкость в плоскости XOZ (п. 10.4.1)": calc_lam_y,
            "K_исп гибк. XOZ (п. 10.4.1)": round(chk_lam["k_lam_y"], 3),
            "Предельная гибкость стенки из условия местной устойчивости (пп. 7.3.2, 7.3.11, 8.5.1–8.5.8, 9.4.2, 9.4.3, 9.4.9)": calc_loc_w,
            "K_исп стенка (пп. 7.3.2, 7.3.11, 8.5.1–8.5.8, 9.4.2, 9.4.3, 9.4.9)": round(chk_loc["k_loc_w"], 3),
            "Предельная гибкость свеса полки (поясного листа) из условия местной устойчивости (пп. 7.3.8, 7.3.11, 8.5.18, 9.4.7, 9.4.9)": calc_loc_f,
            "K_исп полка (пп. 7.3.8, 7.3.11, 8.5.18, 9.4.7, 9.4.9)": round(chk_loc["k_loc_f"], 3),
            "РСУ Прочность и N+M": f"{best_rsu['str'][0]:.3f} [{c_str}]",
            "РСУ Устойчивость XOY/XOZ": f"{best_rsu['stab'][0]:.3f} [{c_stab}]",
            "РСУ Гибкость": f"{best_rsu['lam'][0]:.3f} [{c_lam}]",
            "РСУ Местная уст. стенки/полки": f"{best_rsu['loc'][0]:.3f} [{c_loc}]",
            "Нов. K_исп": round(k_gov, 3),
            "Цель K": round(k_target, 2),
            "Статус": verdict,
            "_i1": i1,
            "_i2": i2,
        })

    coords = nodes_df[["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
    return pd.DataFrame(res_rows), pd.DataFrame(iter_log), coords, U_env, sum(init_mass_list), set_found
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Итерационный подбор сечений фермы (СП 16.13330 / SCAD)", layout="wide")
st.title("Автоматический подбор сечений элементов фермы по СП 16.13330 и РСУ")

with st.sidebar:
    st.header("1. Нормы, кривая устойчивости и сортамент")
    steel_grade = st.selectbox("Марка стали (СП 16.13330):", list(STEEL_PROPS.keys()), index=1)
    gamma_c = st.number_input("Коэф. условий работы γc:", 0.70, 1.10, 1.00, 0.05)
    kn_net = st.number_input("Коэф. ослабления нетто An/A (п. 7.1.1):", 0.70, 1.00, 1.00, 0.05)
    curve_type = st.selectbox(
        "Кривая устойчивости (табл. 7 СП 16.13330):",
        [
            "a (α=0.03, β=0.06 — замкнутые трубы)",
            "b (α=0.04, β=0.09 — прокатные)",
            "c (α=0.04, β=0.14 — составные)",
        ],
        index=0,
    )
    mux_chord = st.number_input("Коэф. расчётной длины пояса μx (как в КЭ SCAD):", 0.5, 2.0, 1.0, 0.05)
    type_filter = st.selectbox(
        "Тип сечений для подбора:",
        [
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
        ],
    )
    unify_by_group = st.checkbox("Унифицировать сечение внутри каждой группы", value=True)
    add_sw = st.checkbox("Учитывать собственный вес в загружении L1", value=True)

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
            l_up = xl.parse("Нагрузки")
            if "Загружение" not in l_up.columns:
                l_up["Загружение"] = "L1"
            st.session_state["opt_loads"] = l_up
            st.success("Ферма успешно загружена!")
        except Exception as e:
            st.error(f"Ошибка чтения Excel: {e}")

if curve_type.startswith("a"):
    alpha_crv, beta_crv = 0.03, 0.06
elif curve_type.startswith("b"):
    alpha_crv, beta_crv = 0.04, 0.09
else:
    alpha_crv, beta_crv = 0.04, 0.14

if "opt_nodes" not in st.session_state:
    nd, ed, ld = get_default_truss()
    st.session_state["opt_nodes"] = nd
    st.session_state["opt_elems"] = ed
    st.session_state["opt_loads"] = ld

if "rsu_df" not in st.session_state:
    st.session_state["rsu_df"] = pd.DataFrame([
        {
            "Сочетание": "L1", "k_L1": 1.0, "k_L2": 0.0, "k_L3": 0.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L2", "k_L1": 0.0, "k_L2": 1.0, "k_L3": 0.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L3", "k_L1": 0.0, "k_L2": 0.0, "k_L3": 1.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L1+L2", "k_L1": 1.0, "k_L2": 1.0, "k_L3": 0.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L1+L3", "k_L1": 1.0, "k_L2": 0.0, "k_L3": 1.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L2+L3", "k_L1": 0.0, "k_L2": 1.0, "k_L3": 1.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
        {
            "Сочетание": "L1+L2+L3", "k_L1": 1.0, "k_L2": 1.0, "k_L3": 1.0,
            "Прочность и N+M (пп. 7.1.1, 9.1.1)": True,
            "Устойчивость XOY/XOZ (пп. 7.1.3, 7.2.2)": True,
            "Гибкость (п. 10.4.1)": True,
            "Местная уст. стенки/полки (п. 7.3)": True,
        },
    ])

target_k_dict = {
    "Нижний пояс": 1.0,
    "Верхний пояс": 1.0,
    "Опорная стойка": 1.0,
    "Стойка": 1.0,
    "Раскос": 1.0,
}

tab1, tab2, tab3 = st.tabs([
    "📝 Исходная геометрия, раскрепление, нагрузки и РСУ",
    "📊 Подобранные сечения и проверки СП 16 / SCAD",
    "📐 Плоская 2D-схема и сводка проверок",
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
        bot_brace_lbl = st.selectbox("Раскрепление нижнего пояса из плоскости:", opt_keys, index=0)
        bot_custom_m = (
            st.number_input("Расчётная длина нижнего пояса lef,y, м:", 0.5, 60.0, 6.0, 0.5)
            if brace_options[bot_brace_lbl] is None
            else None
        )

    def _avg_chord_len(df_src, grp_name, fallback_m=3.0):
        sub = df_src[df_src["Группа"] == grp_name] if "Группа" in df_src.columns else pd.DataFrame()
        if sub.empty:
            return fallback_m
        nd_idx = st.session_state["opt_nodes"].set_index("Узел")
        lens = []
        for _, er in sub.iterrows():
            u1, u2 = er.get("Узел 1"), er.get("Узел 2")
            if u1 in nd_idx.index and u2 in nd_idx.index:
                p1 = nd_idx.loc[u1, ["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
                p2 = nd_idx.loc[u2, ["X, м", "Y, м", "Z, м"]].astype(float).to_numpy()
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
        "Раскос": 2.0,
    }

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.subheader("Узлы и опоры")
        nodes_df = st.data_editor(
            st.session_state["opt_nodes"],
            num_rows="dynamic",
            use_container_width=True,
            key="ed_onodes",
        )
        st.subheader("Узловые нагрузки (кН) по загружениям L1, L2, L3")
        _base_loads = st.session_state["opt_loads"].copy()
        if "Загружение" not in _base_loads.columns:
            _base_loads["Загружение"] = "L1"
        loads_df = st.data_editor(
            _base_loads,
            num_rows="dynamic",
            use_container_width=True,
            key="ed_oloads",
            column_config={
                "Загружение": st.column_config.SelectboxColumn(
                    "Загружение",
                    options=["L1", "L2", "L3"],
                    default="L1",
                    required=True,
                ),
            },
        )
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
                    required=True,
                ),
                "Начальный профиль": st.column_config.SelectboxColumn(
                    "Начальный профиль",
                    options=[it["name"] for it in CATALOG_ITEMS],
                    required=True,
                ),
            },
        )

    st.subheader("Сочетания нагрузок (РСУ) для проверок СП 16.13330")
    st.caption("Для каждой проверки подбирается и отображается максимум K_исп среди отмеченных сочетаний.")
    rsu_df = st.data_editor(
        st.session_state["rsu_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="ed_rsu_table",
    )

try:
    allowed_cat = filter_catalog_by_type(type_filter)
    Ry_val = STEEL_PROPS[steel_grade]["Ry"]
    Ru_val = STEEL_PROPS[steel_grade]["Ru"]
    res_df, log_df, coords, U_vec, init_mass, set_found = optimize_truss_sections(
        nodes_df,
        elems_df,
        loads_df,
        rsu_df,
        target_k_dict=target_k_dict,
        allowed_catalog=allowed_cat,
        Ry_mpa=Ry_val,
        Ru_mpa=Ru_val,
        gamma_c=gamma_c,
        kn_net=kn_net,
        mux_chord=mux_chord,
        alpha_crv=alpha_crv,
        beta_crv=beta_crv,
        unify_by_group=unify_by_group,
        add_sw=add_sw,
        brace_mult=brace_mult,
    )

    with tab2:
        if unify_by_group and not set_found:
            st.warning(
                "Не найден согласованный по ширине граней комплект труб в текущем сортаменте — "
                "применён независимый подбор по группам."
            )

        m1, m2, m3, m4 = st.columns(4)
        tot_mass = res_df["Масса, кг"].sum()
        max_k_init = res_df["Исх. K_исп"].max()
        max_k_new = res_df["Нов. K_исп"].max()
        max_uz = abs(U_vec.reshape((-1, 3))[:, 2]).max() * 1000.0
        m1.metric(
            "Масса фермы (Было → Стало)",
            f"{tot_mass:.1f} кг",
            delta=f"{tot_mass - init_mass:+.1f} кг (было {init_mass:.1f})",
        )
        m2.metric(
            "Макс. K_исп (Было → Стало)",
            f"{max_k_new:.3f}",
            delta=f"{max_k_new - max_k_init:+.3f} (было {max_k_init:.3f})",
            delta_color="inverse",
        )
        m3.metric("Макс. вертикальный прогиб", f"{max_uz:.2f} мм")
        m4.metric("Итераций подбора", f"{len(log_df)}")

        st.subheader("Ведомость подобранных сечений и всех проверок (СП 16.13330.2017 / SCAD)")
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
            rsu_df.to_excel(writer, sheet_name="РСУ", index=False)
        st.download_button(
            "📥 Скачать ведомость подобранных сечений и РСУ (.xlsx)",
            data=buf.getvalue(),
            file_name="podbor_secheniy_fermy_SP16_SCAD.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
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
                showlegend=False,
            ))

            t_pos = 0.32 if r["Группа"] == "Раскос" else 0.50
            tx = p1[0] + t_pos * (p2[0] - p1[0])
            tz = p1[2] + t_pos * (p2[2] - p1[2])
            fig2d.add_annotation(
                x=tx,
                y=tz,
                text=f"<b>{st_num}</b>",
                showarrow=False,
                font=dict(size=10, color=col_c),
                bgcolor="rgba(255, 255, 255, 0.85)",
                borderpad=1.5,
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
            showlegend=False,
        ))

        for _, n_in in nodes_df.iterrows():
            ox, oz = float(n_in["X, м"]), float(n_in["Z, м"])
            if bool(n_in.get("Опора X", False)) and bool(n_in.get("Опора Z", False)):
                fig2d.add_trace(go.Scatter(
                    x=[ox],
                    y=[oz - 0.14],
                    mode="markers",
                    marker=dict(symbol="triangle-up", size=14, color="crimson"),
                    hoverinfo="skip",
                    showlegend=False,
                ))
            elif bool(n_in.get("Опора Z", False)):
                fig2d.add_trace(go.Scatter(
                    x=[ox],
                    y=[oz - 0.14],
                    mode="markers",
                    marker=dict(symbol="triangle-up", size=14, color="darkorange"),
                    hoverinfo="skip",
                    showlegend=False,
                ))

        fig2d.update_layout(
            xaxis=dict(title="X, м", showgrid=True, zeroline=False),
            yaxis=dict(title="Z, м", showgrid=True, zeroline=False, scaleanchor="x", scaleratio=1),
            height=460,
            margin=dict(l=20, r=20, t=20, b=20),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig2d, use_container_width=True, key="flat_2d_opt_tab3")
        st.caption(
            "Цвета стержней: 🟢 зелёный — высокая загрузка (0.70–0.90); "
            "🔵 синий — запас по гибкости/устойчивости (< 0.70); "
            "🟠 оранжевый — предельная загрузка (0.90–1.00); 🔴 красный — перегрузка (> 1.0)."
        )

        st.subheader("Сводка коэффициентов использования по проверкам и сравнение с 1,0")
        k_check_df = pd.DataFrame({
            "№ стержня": res_df["Стержень"].astype(int),
            "Группа": res_df["Группа"],
            "Подобранный профиль": res_df["Подобранный профиль"],
            "Усилие N, кН": res_df["Усилие N, кН"],
            "K прочн. (п. 7.1.1)": res_df["K прочн."],
            "K по Ru (п. 7.1.2)": res_df["K_исп по Ru (п. 7.1.2)"],
            "K N+M (п. 9.1.1)": res_df["K_исп (п. 9.1.1)"],
            "K уст. XOY": res_df["K_исп XOY (пп. 7.1.3, 7.2.2)"],
            "K уст. XOZ": res_df["K_исп XOZ (пп. 7.1.3, 7.2.2)"],
            "K гибк. XOY": res_df["K_исп гибк. XOY (п. 10.4.1)"],
            "K гибк. XOZ": res_df["K_исп гибк. XOZ (п. 10.4.1)"],
            "K стенка (п. 7.3)": res_df["K_исп стенка (пп. 7.3.2, 7.3.11, 8.5.1–8.5.8, 9.4.2, 9.4.3, 9.4.9)"],
            "K полка (п. 7.3)": res_df["K_исп полка (пп. 7.3.8, 7.3.11, 8.5.18, 9.4.7, 9.4.9)"],
            "Наибольший K_исп": res_df["Нов. K_исп"],
            "Запас до 1,0 (1 - K_макс)": (1.0 - res_df["Нов. K_исп"]).round(3),
            "Сравнение с 1,0": res_df["Нов. K_исп"].apply(
                lambda k: f"✅ {k:.3f} ≤ 1,0 (проходит)" if k <= 1.0 else f"❌ {k:.3f} > 1,0 (не проходит)"
            ),
        })
        st.dataframe(k_check_df, use_container_width=True, hide_index=True)

except Exception as exc:
    st.error(f"Ошибка расчёта: {exc}")
