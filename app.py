import math
import re
from types import SimpleNamespace
import pandas as pd
from sortament_db import get_full_sortament

SORTAMENT = get_full_sortament()

STEEL_PROPS = {
    "C235": {"Ry": 230.0, "Ru": 360.0},
    "C245": {"Ry": 240.0, "Ru": 370.0},
    "C255": {"Ry": 245.0, "Ru": 380.0},
    "C345": {"Ry": 320.0, "Ru": 470.0},
    "C355": {"Ry": 345.0, "Ru": 470.0},
    "C390": {"Ry": 380.0, "Ru": 540.0},
}

MU_DEFAULT = {
    "Нижний пояс": 1.0,
    "Верхний пояс": 1.0,
    "Опорная стойка": 1.0,
    "Стойка": 0.8,
    "Раскос": 0.9,
}

E_STEEL_MPA = 206000.0
GAMMA_C_DEFAULT = 1.0
def _extract_dims_from_name(name):
    nums = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", str(name))]
    if len(nums) >= 3:
        b, h, t = nums[0], nums[1], nums[2]
        return b, h, t
    if len(nums) == 2:
        b, t = nums[0], nums[1]
        return b, b, t
    return None, None, None


def _approx_tube_section(b_mm, h_mm, t_mm):
    b_cm = b_mm / 10.0
    h_cm = h_mm / 10.0
    t_cm = t_mm / 10.0
    bi = max(b_cm - 2.0 * t_cm, 0.0)
    hi = max(h_cm - 2.0 * t_cm, 0.0)
    area_cm2 = max(b_cm * h_cm - bi * hi, 0.01)
    ix = (b_cm * (h_cm ** 3) - bi * (hi ** 3)) / 12.0
    iy = (h_cm * (b_cm ** 3) - hi * (bi ** 3)) / 12.0
    i_min_cm = math.sqrt(max(min(ix, iy), 1e-6) / area_cm2)
    return area_cm2, i_min_cm
def resolve_profile_geometry(name, raw_vals=None):
    """Извлекает A (см²), i_min (см), b (мм), h (мм), t (мм) из SORTAMENT или размеров трубы."""
    if raw_vals is None and isinstance(SORTAMENT, dict):
        raw_vals = SORTAMENT.get(name, None)
    if raw_vals is None and isinstance(SORTAMENT, dict):
        for k, v in SORTAMENT.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    if str(sk) == str(name) or f"{k}: {sk}" == str(name):
                        raw_vals = sv
                        break
            elif str(k) == str(name):
                raw_vals = v
            if raw_vals is not None:
                break

    b_mm, h_mm, t_mm = _extract_dims_from_name(name)
    area_cm2 = None
    i_min_cm = None

    if isinstance(raw_vals, dict):
        area_cm2 = raw_vals.get("A") or raw_vals.get("area") or raw_vals.get("F")
        i_min_cm = raw_vals.get("i_min") or raw_vals.get("i") or raw_vals.get("iy")
        b_mm = raw_vals.get("b", b_mm)
        h_mm = raw_vals.get("h", h_mm or b_mm)
        t_mm = raw_vals.get("t", t_mm)
    elif isinstance(raw_vals, (tuple, list)):
        nums = []
        for x in raw_vals:
            try:
                nums.append(float(str(x).replace(",", ".")))
            except (TypeError, ValueError):
                continue
        if len(nums) >= 2:
            area_cm2, i_min_cm = nums[0], nums[1]
        if len(nums) >= 5 and (b_mm is None or t_mm is None):
            b_mm, h_mm, t_mm = nums[2], nums[3], nums[4]

    if b_mm is None or t_mm is None or b_mm <= 0 or t_mm <= 0:
        return None
    if h_mm is None or h_mm <= 0:
        h_mm = b_mm

    calc_a, calc_i = _approx_tube_section(float(b_mm), float(h_mm), float(t_mm))
    area_cm2 = float(area_cm2) if area_cm2 else calc_a
    i_min_cm = float(i_min_cm) if i_min_cm else calc_i

    return {
        "name": str(name),
        "A": area_cm2,
        "i_min": i_min_cm,
        "b": float(b_mm),
        "h": float(h_mm),
        "t": float(t_mm),
    }
def collect_profiles():
    """Преобразует SORTAMENT любого формата в список нормализованных словарей труб."""
    items = []
    if isinstance(SORTAMENT, dict):
        for k, v in SORTAMENT.items():
            if isinstance(v, dict) and not any(key in v for key in ("A", "area", "b", "t")):
                for sk, sv in v.items():
                    items.append((str(sk), sv))
            else:
                items.append((str(k), v))
    elif isinstance(SORTAMENT, (list, tuple)):
        for entry in SORTAMENT:
            if isinstance(entry, dict):
                nm = entry.get("name") or entry.get("profile") or ""
                items.append((str(nm), entry))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                items.append((str(entry[0]), entry[1:]))

    profiles = []
    seen = set()
    for name, raw_vals in items:
        geom = resolve_profile_geometry(name, raw_vals)
        if geom is None:
            continue
        key = (geom["name"], round(geom["b"], 2), round(geom["t"], 2))
        if key in seen:
            continue
        seen.add(key)
        profiles.append(geom)

    profiles.sort(key=lambda p: (p["A"], p["b"], p["t"]))
    return profiles
def buckling_phi(lam_bar):
    """Коэффициент продольного изгиба phi для замкнутых труб (кривая a, СП 16.13330)."""
    if lam_bar <= 0.4:
        return 1.0
    alpha = 0.03 + 0.06 * lam_bar
    delta = 9.87 * (1.0 - alpha + 0.09 * lam_bar) + lam_bar ** 2
    denom = delta + math.sqrt(max(delta ** 2 - 39.48 * (lam_bar ** 2), 0.0))
    phi = (7.6 / denom) if denom > 0 else 1.0
    return max(min(phi, 1.0), 0.02)


def limit_slenderness(group_name, is_compressed):
    if is_compressed:
        if "пояс" in group_name or group_name == "Опорная стойка":
            return 120.0
        return 150.0
    if "пояс" in group_name:
        return 250.0
    return 300.0


def check_member_sp16(profile, group_name, n_kn, length_m, steel="C255", mu=None, gamma_c=GAMMA_C_DEFAULT):
    """Проверяет стержень на осевое усилие n_kn (+ растяжение, - сжатие)."""
    props = STEEL_PROPS.get(steel, STEEL_PROPS["C255"])
    ry_mpa = props["Ry"]
    a_m2 = profile["A"] * 1e-4
    i_m = profile["i_min"] * 1e-2
    mu_val = MU_DEFAULT.get(group_name, 1.0) if mu is None else float(mu)

    lam = (mu_val * length_m) / max(i_m, 1e-6)
    is_comp = n_kn < 0.0
    if lam > limit_slenderness(group_name, is_comp):
        return False

    sigma_mpa = abs(n_kn) * 1e-3 / max(a_m2, 1e-8)
    if sigma_mpa > ry_mpa * gamma_c:
        return False

    if is_comp:
        lam_bar = lam * math.sqrt(ry_mpa / E_STEEL_MPA)
        phi = buckling_phi(lam_bar)
        if sigma_mpa > phi * ry_mpa * gamma_c:
            return False

    return True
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
            lambda p: p.b == B and p.t >= t_min_main and (p.b / p.t) <= 30.0,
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
def run_truss_selection(profiles_from_db, check_group, group_lengths, t_min_main=3.0, t_min_sec=2.0):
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

    best = select_truss_set(
        wrapped_profiles,
        checks,
        t_min_main=t_min_main,
        t_min_sec=t_min_sec,
    )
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
def design_truss_members(members, steel="C255", mu_overrides=None, t_min_main=3.0, t_min_sec=2.0):
    """
    members: список словарей вида:
      {"group": "Верхний пояс", "N_kN": -180.0, "L_m": 3.0}
    Возвращает (selected_by_group, summary_df).
    """
    profiles = collect_profiles()
    if not profiles:
        raise ValueError("Сортамент SORTAMENT пуст или не содержит трубных профилей.")

    by_group = {}
    for m in members:
        grp = m["group"]
        by_group.setdefault(grp, []).append(m)

    group_lengths = {
        grp: sum(float(m["L_m"]) for m in items)
        for grp, items in by_group.items()
    }
    for req in ("Верхний пояс", "Нижний пояс", "Опорная стойка", "Стойка"):
        group_lengths.setdefault(req, 0.0)
    if "Приопорный раскос" not in group_lengths and "Раскос" not in group_lengths:
        group_lengths["Раскос"] = 0.0

    mu_map = dict(MU_DEFAULT)
    if mu_overrides:
        mu_map.update(mu_overrides)

    def check_group(grp, profile):
        items = by_group.get(grp, [])
        if not items:
            return True
        return all(
            check_member_sp16(
                profile=profile,
                group_name=grp,
                n_kn=float(item["N_kN"]),
                length_m=float(item["L_m"]),
                steel=steel,
                mu=mu_map.get(grp, 1.0),
            )
            for item in items
        )

    selected = run_truss_selection(
        profiles,
        check_group,
        group_lengths,
        t_min_main=t_min_main,
        t_min_sec=t_min_sec,
    )
    if selected is None:
        raise ValueError("Не найден согласованный комплект труб в текущем сортаменте.")

    rows = []
    for grp, prof in selected.items():
        items = by_group.get(grp, [])
        if not items:
            continue
        total_len = sum(float(m["L_m"]) for m in items)
        mass_kg = prof["A"] * 0.785 * total_len
        rows.append(
            {
                "Группа": grp,
                "Подобранный профиль": prof["name"],
                "Кол_во": len(items),
                "b, мм": prof["b"],
                "t, мм": prof["t"],
                "A, см²": round(prof["A"], 2),
                "Масса, кг": round(mass_kg, 1),
            }
        )

    return selected, pd.DataFrame(rows)
if __name__ == "__main__":
    sample_members = (
        [{"group": "Верхний пояс", "N_kN": -145.0, "L_m": 1.5} for _ in range(12)]
        + [{"group": "Нижний пояс", "N_kN": 120.0, "L_m": 1.5} for _ in range(12)]
        + [{"group": "Опорная стойка", "N_kN": -85.0, "L_m": 1.8} for _ in range(2)]
        + [{"group": "Раскос", "N_kN": -65.0, "L_m": 2.34} for _ in range(24)]
        + [{"group": "Стойка", "N_kN": -25.0, "L_m": 1.8} for _ in range(11)]
    )
    _, df_result = design_truss_members(sample_members, steel="C255")
    print(df_result.to_string(index=False))
