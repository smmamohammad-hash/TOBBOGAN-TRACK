import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from mpl_toolkits.mplot3d import Axes3D

# ==================== ثابت‌ها ====================
G = 9.81

# ==================== توابع کمکی ====================
def compute_cumulative_length(points, eps=1e-9):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2: return np.zeros(len(pts))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    seg[seg < eps] = 0.0
    return np.concatenate(([0.0], np.cumsum(seg)))

def compute_r_prime(points, s, eps=1e-9):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2: return np.zeros_like(pts)
    r_p = np.gradient(pts, s, axis=0, edge_order=2)
    return np.nan_to_num(r_p, nan=0.0, posinf=0.0, neginf=0.0)

def smooth_derivatives(r_prime, window=21, poly=3):
    n = len(r_prime)
    if n < window:
        w = n if n % 2 == 1 else n-1
        if w < 3: return r_prime
        window = w
    return savgol_filter(r_prime, window_length=window, polyorder=poly, axis=0, mode='interp')

def compute_tangent_from_rprime(r_prime, eps=1e-9):
    norms = np.linalg.norm(r_prime, axis=1)
    norms = np.clip(norms, eps, None)
    return r_prime / norms[:, None]

def compute_longitudinal_slope(u_t):
    dots = np.clip(u_t[:,2], -1.0, 1.0)
    slope = np.pi/2 - np.arccos(dots)
    return np.degrees(slope)

def compute_tangential_acceleration(u_t, g=G):
    return -g * u_t[:, 2]

def compute_tangential_acceleration_mid(u_t, g=G):
    """Tangential acceleration defined on segments (midpoints)"""
    at_mid = -g * 0.5 * (u_t[1:, 2] + u_t[:-1, 2])
    return at_mid

def compute_normal_acceleration(u_t, a_t, g=G):
    a_global = np.array([0.0, 0.0, -g])
    return a_global - (a_t[:, None] * u_t)

def compute_normal_vector(a_n, eps=1e-9):
    norms = np.linalg.norm(a_n, axis=1)
    small = norms < eps
    norms = np.clip(norms, eps, None)
    u_n = a_n / norms[:, None]
    u_n[small] = np.nan
    return u_n

def align_vector_field_continuous(vectors):
    v = np.asarray(vectors, dtype=float).copy()
    n = len(v)
    if n == 0: return v
    valid = ~np.isnan(v).any(axis=1)
    idx = np.where(valid)[0]
    if idx.size == 0: return v
    first = idx[0]
    for i in range(first+1, n):
        if not valid[i]: continue
        j = i - 1
        while j >= 0 and not valid[j]: j -= 1
        if j < 0: continue
        if np.dot(v[i], v[j]) < 0:
            v[i] = -v[i]
    return v

def compute_binormal(u_t, u_n):
    b = np.cross(u_t, u_n)
    norms = np.linalg.norm(b, axis=1)
    with np.errstate(invalid='ignore'):
        b_norm = np.where(norms[:, None] > 0, b / norms[:, None], np.nan)
    return b_norm

def compute_radius(points, window=21, poly=3, eps=1e-9):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3: return np.full(len(pts), np.nan)
    s = compute_cumulative_length(pts, eps)
    r_p_raw = compute_r_prime(pts, s, eps)
    r_p = smooth_derivatives(r_p_raw, window=window, poly=poly)
    r_pp = np.gradient(r_p, s, axis=0, edge_order=2)
    num = np.linalg.norm(r_p, axis=1) ** 3
    den = np.linalg.norm(np.cross(r_p, r_pp), axis=1)
    den = np.clip(den, eps, None)
    rho = num / den
    rho[~np.isfinite(rho)] = np.nan
    return rho



def compute_velocity_kinematic(s, a_t, v0=0.0):
    n = len(s)
    v = np.zeros(n)
    v[0] = v0
    for i in range(1, n):
        ds = s[i] - s[i-1]
        avg_at = (a_t[i] + a_t[i-1]) / 2.0
        term = v[i-1]**2 + 2 * avg_at * ds
        v[i] = np.sqrt(max(0.0, term))
    return v



def compute_speed_from_energy(z, g=G, v0=0.0):
    """
    Speed from energy conservation (no friction, gravity only)

    v^2 = v0^2 + 2 g (z0 - z)
    """
    z = np.asarray(z, dtype=float)
    z0 = z[0]
    dz = z0 - z
    dz = np.maximum(dz, 0.0)
    return np.sqrt(v0**2 + 2.0 * g * dz)


def build_edges(center_points, r_prime, width, eps=1e-9):
    pts = np.asarray(center_points, dtype=float)
    n = len(pts)
    left = np.zeros((n,3)); right = np.zeros((n,3))
    vertical = np.array([0.0, 0.0, 1.0])
    is_scalar = np.isscalar(width)
    for i, p in enumerate(pts):
        t = r_prime[i] if i < len(r_prime) else np.array([1.0,0.0,0.0])
        tnorm = np.linalg.norm(t)
        t_unit = t/tnorm if tnorm > eps else np.array([1.0,0.0,0.0])
        normal = np.cross(vertical, t_unit)
        nnorm = np.linalg.norm(normal)
        normal_unit = normal/nnorm if nnorm > eps else np.array([1.0,0.0,0.0])
        w = width/2.0 if is_scalar else width[i]/2.0
        left[i] = p + w * normal_unit
        right[i] = p - w * normal_unit
    return left, right

def compute_transversal_slope_from_edges(left_pts, right_pts, u_b, eps=1e-9):
    delta_lr = np.asarray(right_pts, dtype=float) - np.asarray(left_pts, dtype=float)
    norms = np.linalg.norm(delta_lr, axis=1)
    norms = np.clip(norms, eps, None)
    unit_lr = delta_lr / norms[:, None]
    dot = np.einsum('ij,ij->i', unit_lr, u_b)
    return np.degrees(np.pi/2 - np.arccos(np.clip(dot, -1.0, 1.0)))

# ==================== محاسبه هندسه مسیر ====================
def compute_geometry_local(center_points, width, smooth_window=21, smooth_poly=3, eps=1e-9):
    pts = np.asarray(center_points, dtype=float)
    n = len(pts)
    if n == 0: raise ValueError("No points.")
    s = compute_cumulative_length(pts, eps)

    r_p_raw = compute_r_prime(pts, s, eps)
    r_p = smooth_derivatives(r_p_raw, window=smooth_window, poly=smooth_poly)
    r_pp = np.gradient(r_p, s, axis=0, edge_order=2)

    u_t = compute_tangent_from_rprime(r_p, eps)
    slope_long = compute_longitudinal_slope(u_t)
    
    # --- Tangential acceleration (defined on segments) ---
    a_t_mid = compute_tangential_acceleration_mid(u_t, G)

    # Map to nodes only for reporting/plotting
    a_t = np.zeros(len(s))
    a_t[1:-1] = 0.5 * (a_t_mid[1:] + a_t_mid[:-1])
    a_t[0] = a_t_mid[0]
    a_t[-1] = a_t_mid[-1]


    a_n_vec = compute_normal_acceleration(u_t, a_t, G)
    u_n_acc = compute_normal_vector(a_n_vec, eps)
    u_n_acc = align_vector_field_continuous(u_n_acc)

    proj = np.einsum('ij,ij->i', r_pp, u_t)[:, None] * u_t
    curv_vec = r_pp - proj
    curv_norm = np.linalg.norm(curv_vec, axis=1)
    u_n_geom = np.full_like(curv_vec, np.nan)
    valid_geom = curv_norm > eps
    u_n_geom[valid_geom] = curv_vec[valid_geom] / curv_norm[valid_geom][:, None]
    u_n_geom = align_vector_field_continuous(u_n_geom)

    dot = np.einsum('ij,ij->i', np.nan_to_num(u_n_acc, 0.0), np.nan_to_num(u_n_geom, 0.0))
    angle_deg = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    
    use_geom = ~np.isnan(u_n_geom).any(axis=1)
    u_n_final = np.where(use_geom[:, None], u_n_geom, u_n_acc)
    u_n_final = align_vector_field_continuous(u_n_final)
    u_b = compute_binormal(u_t, u_n_final)

    rho = compute_radius(pts, window=smooth_window, poly=smooth_poly, eps=eps)
    v = compute_velocity_kinematic(s, a_t, v0=0.0)


    with np.errstate(divide='ignore', invalid='ignore'):
        g_force_lat = (v**2 / rho) / G
    g_force_lat = np.nan_to_num(g_force_lat)

    left_pts, right_pts = build_edges(pts, r_p, width, eps)
    slope_trans = compute_transversal_slope_from_edges(left_pts, right_pts, u_b, eps)

    df = pd.DataFrame({
        "t": s,
        "X": pts[:,0], "Y": pts[:,1], "Z": pts[:,2],
        "u_t_x": u_t[:,0], "u_t_y": u_t[:,1], "u_t_z": u_t[:,2],
        "u_n_x": u_n_final[:,0], "u_n_y": u_n_final[:,1], "u_n_z": u_n_final[:,2],
        "u_b_x": u_b[:,0], "u_b_y": u_b[:,1], "u_b_z": u_b[:,2],
        "radius": rho,
        "slope_long": slope_long,
        "slope_trans": slope_trans,
        "a_t": a_t,
        "v": v,
        "G_force": g_force_lat,
        "angle_acc_geom_deg": angle_deg
    })

    df["slope_long_abs"] = np.abs(df["slope_long"])
    df["slope_trans_abs"] = np.abs(df["slope_trans"])


    df["flag_radius"] = df["radius"] < 9.0
    df["flag_slope_trans"] = np.abs(df["slope_trans"]) > 25.0
    df["flag_slope_long"] = np.abs(df["slope_long"]) > 35.0
    df["flag_speed"] = df["v"] > 11.11
    df["flag_at"] = np.abs(df["a_t"]) > 3.0
    df["flag_G_force"] = df["G_force"] > 3.0

    return df, left_pts, right_pts, u_t, u_n_acc, u_n_geom, u_n_final, u_b

# ==================== Catmull-Rom (centripetal) interpolation ====================
def _parameterize(P, alpha=0.5, eps=1e-9):
    t = [0.0]
    for i in range(1, len(P)):
        d = np.linalg.norm(P[i] - P[i-1])
        if d < eps:
            d = eps   # جلوگیری از t_i == t_{i-1}
        t.append(t[-1] + d**alpha)
    return np.array(t)

def _catmull_rom_segment(p0, p1, p2, p3, n_points=50, alpha=0.5):
    # returns samples from t1 to t2 inclusive of endpoints
    P = np.vstack([p0, p1, p2, p3])
    t = _parameterize(P, alpha=alpha)
    t0, t1, t2, t3 = t
    # parameter values to sample between t1 and t2
    ts = np.linspace(t1, t2, n_points, endpoint=False)  # exclude last to avoid duplicates
    ts = ts.reshape(-1,1)

    # Helper linear interpolation
    def L(ti, tj, Pi, Pj):
        denom = (tj - ti)
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        return ( (tj - ts)/denom ) * Pi + ( (ts - ti)/denom ) * Pj

    A1 = L(t0, t1, P[0], P[1])
    A2 = L(t1, t2, P[1], P[2])
    A3 = L(t2, t3, P[2], P[3])

    B1 = L(t0, t2, A1, A2)
    B2 = L(t1, t3, A2, A3)

    C  = L(t1, t2, B1, B2)
    return C.reshape(-1,3)

def catmull_rom_spline(P, n_points_per_segment=50, alpha=0.5):
    P = np.asarray(P, dtype=float)
    m = len(P)
    if m == 0:
        return P
    if m == 1:
        return P.copy()
    if m == 2:
        # linear interpolation between two points but keep endpoints
        t = np.linspace(0,1,max(2,n_points_per_segment))
        return np.column_stack(((1-t)*P[0,0] + t*P[1,0],
                                (1-t)*P[0,1] + t*P[1,1],
                                (1-t)*P[0,2] + t*P[1,2]))
    # For m >= 3, build chain. pad endpoints by repeating first/last to ensure full coverage
    # produce samples for segments i=0..m-2 using control points p_{i-1}, p_i, p_{i+1}, p_{i+2}
    # For first and last segments, replicate end control points.
    extended = []
    for i in range(-1, m-2):
        p0 = P[max(i,0)]
        p1 = P[i+1]
        p2 = P[i+2]
        p3 = P[min(i+3, m-1)]
        seg = _catmull_rom_segment(p0, p1, p2, p3, n_points=n_points_per_segment, alpha=alpha)
        extended.append(seg)
    curve = np.vstack(extended)
    # ensure last original point is appended
    curve = np.vstack((curve, P[-1].reshape(1,3)))
    # Ensure first original point is exactly the first sample
    curve[0] = P[0]
    return curve

# ==================== رسم سه‌بعدی (حالت A: فقط منحنی interpolated) ====================
def plot_3d_centerline(points, left_pts=None, right_pts=None, show_frames=False,
                       u_t=None, u_n=None, u_b=None, frame_step=20, frame_scale=0.05,
                       n_interp_per_segment=50):
    # points is the raw input points (will be interpolated here)
    pts_raw = np.asarray(points, dtype=float)
    # create Catmull-Rom interpolated curve that passes through raw points
    pts_interp = catmull_rom_spline(pts_raw, n_points_per_segment=n_interp_per_segment, alpha=0.5)

    fig = plt.figure(figsize=(12,9))
    ax = fig.add_subplot(111, projection='3d')

    # Plot interpolated smooth curve (primary)
    ax.plot(pts_interp[:,0], pts_interp[:,1], pts_interp[:,2], '-k', linewidth=2, label='Interpolated Centerline')

    # Optionally plot original points faintly for reference (not required but helpful)
    ax.scatter(pts_raw[:,0], pts_raw[:,1], pts_raw[:,2], c='red', s=20, label='Raw Points')

    # Plot edges if provided (these should be interpolated to match interp curve externally)
    if left_pts is not None: ax.plot(left_pts[:,0], left_pts[:,1], left_pts[:,2], '--', color='tab:blue', label='Left edge')
    if right_pts is not None: ax.plot(right_pts[:,0], right_pts[:,1], right_pts[:,2], '--', color='tab:orange', label='Right edge')

    if show_frames and (u_t is not None):
        # u_t/u_n/u_b are expected to be provided interpolated to the plotting samples
        scale = frame_scale * max(np.ptp(pts_interp[:,0]), np.ptp(pts_interp[:,1]), max(1e-6, np.ptp(pts_interp[:,2])))
        n = len(pts_interp)
        for i in range(0, n, max(1, frame_step)):
            o = pts_interp[i]; ut = u_t[i]; un = u_n[i]; ub = u_b[i]
            if not np.isnan(ut).any(): ax.quiver(o[0], o[1], o[2], ut[0], ut[1], ut[2], length=scale, color='r', arrow_length_ratio=0.2)
            if not np.isnan(un).any(): ax.quiver(o[0], o[1], o[2], un[0], un[1], un[2], length=scale, color='g', arrow_length_ratio=0.2)
            if not np.isnan(ub).any(): ax.quiver(o[0], o[1], o[2], ub[0], ub[1], ub[2], length=scale, color='b', arrow_length_ratio=0.2)

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('3D Centerline (Catmull–Rom Interpolated)')
    ax.legend()
    plt.tight_layout()
    plt.show()

# ==================== نمودارها ====================
def plot_with_limit_region(t, y, ylabel, title, limit, limit_side='greater'):
    plt.figure(figsize=(12,5))
    plt.plot(t, y, color='tab:blue', linewidth=2, label=ylabel)
    plt.axhline(limit, color='r', linestyle='--', linewidth=2, label=f"Limit: {limit}")
    if limit_side == 'greater':
        plt.fill_between(t, y, limit, where=(y>limit), color='red', alpha=0.15)
    else:
        plt.fill_between(t, y, limit, where=(y<limit), color='red', alpha=0.15)
    plt.xlabel("Path length (m)"); plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True); plt.legend()
    plt.tight_layout()
    plt.show()

def plot_all_engineering_charts(df):
    t = df["t"].to_numpy()
    plot_with_limit_region(t, df["radius"].to_numpy(), "Radius (m)", "Radius of Curvature (Geometric)", 9.0, limit_side='less')
    plot_with_limit_region(t, df["slope_long"].to_numpy(), "Long Slope (°)", "Longitudinal Slope", 35.0, limit_side='greater')
    plot_with_limit_region(t, df["slope_trans"].to_numpy(), "Trans Slope (°)", "Transversal Slope", 25.0, limit_side='greater')
    plot_with_limit_region(t, df["v"].to_numpy(), "Speed (m/s)", "Speed (Energy Kinematics)", 11.11, limit_side='greater')
    plot_with_limit_region(t, df["a_t"].to_numpy(), "a_t (m/s²)", "Tangential Acceleration", 3.0, limit_side='greater')
    plot_with_limit_region(t, df["G_force"].to_numpy(), "G-Force (g)", "Lateral G-Force (v^2/R)", 3.0, limit_side='greater')

def smooth_points(points, window=31, poly=3):
    # kept as fallback but not used for plotting anymore
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < window:
        w = n if n % 2 == 1 else n-1
        if w < 3: return pts
        window = w
    xs = savgol_filter(pts[:,0], window, poly)
    ys = savgol_filter(pts[:,1], window, poly)
    zs = savgol_filter(pts[:,2], window, poly)
    return np.column_stack((xs, ys, zs))

# ==================== توابع اینترپ/نرمالایز برای رسم ====================
def interp_along_s(s_src, arr_src, s_target, kind='linear', fill_value='extrapolate'):
    arr_src = np.asarray(arr_src, dtype=float)
    if arr_src.ndim == 1:
        f = interp1d(s_src, arr_src, kind=kind, bounds_error=False, fill_value=fill_value)
        return f(s_target)
    out = np.zeros((len(s_target), arr_src.shape[1]))
    for j in range(arr_src.shape[1]):
        f = interp1d(s_src, arr_src[:, j], kind=kind, bounds_error=False, fill_value=fill_value)
        out[:, j] = f(s_target)
    return out

def normalize_field(v, eps=1e-12):
    v = np.asarray(v, dtype=float)
    norms = np.linalg.norm(v, axis=1)
    norms = np.where(norms > eps, norms, np.nan)
    out = np.empty_like(v)
    out[:] = np.nan
    valid = ~np.isnan(norms)
    out[valid] = v[valid] / norms[valid][:, None]
    return out

# ==================== main ====================
if __name__ == "__main__":
    file_path = "book1.xlsx"
    show_local_frames = False
    # use_smoothing_for_plot no longer used for smoothing X,Y,Z — plotting uses Catmull-Rom
    use_smoothing_for_plot = False

    try:
        if file_path.endswith(".xlsx"): df_in = pd.read_excel(file_path)
        elif file_path.endswith(".csv"): df_in = pd.read_csv(file_path)
        else: raise ValueError("فرمت فایل نامعتبر")

        pts_raw = df_in[['X','Y','Z']].to_numpy(dtype=float)

        # محاسبات همیشه روی نقاط خام
        pts_for_calc = pts_raw.copy()

        # =========================
        # برای رسم: از Catmull-Rom استفاده می‌کنیم تا منحنی عبورکننده از نقاط تولید شود
        # نُت: تابع catmull_rom_spline حتماً نقاط اصلی را در خروجی دارد.
        # =========================
        pts_for_plot = catmull_rom_spline(pts_raw, n_points_per_segment=80, alpha=0.5)

        width_col = df_in['Width'].to_numpy(dtype=float) if 'Width' in df_in.columns else 1.0
        width = float(width_col[0]) if np.size(width_col) > 1 else width_col

        # محاسبات روی داده خام
        df_res, left_pts, right_pts, u_t, u_n_acc, u_n_geom, u_n_final, u_b = compute_geometry_local(pts_for_calc, width)

        pd.set_option('display.max_columns', None)
        print("\n--- Result Head (Speed is Kinematic, Radius is Geometric) ---\n")
        print(df_res[['t', 'radius', 'v', 'a_t', 'G_force']].head(20))

        out_xls = "Result_Final.xlsx"
        df_res.to_excel(out_xls, index=False)
        print(f"Saved: {out_xls}")

        # ------------------ هماهنگ سازی بردارها و لبه‌ها روی نقاط رسم ------------------
        s_calc = df_res["t"].to_numpy()
        s_plot = compute_cumulative_length(pts_for_plot)

        # Interpolate left/right and local frames along the plotting curve.
        left_plot  = interp_along_s(s_calc, left_pts,  s_plot)
        right_plot = interp_along_s(s_calc, right_pts, s_plot)
        u_t_plot   = interp_along_s(s_calc, u_t,      s_plot)
        u_n_plot   = interp_along_s(s_calc, u_n_final,s_plot)
        u_b_plot   = interp_along_s(s_calc, u_b,      s_plot)

        u_t_plot = normalize_field(u_t_plot)
        u_n_plot = normalize_field(u_n_plot)
        u_b_plot = normalize_field(u_b_plot)
        # -------------------------------------------------------------------------------

        # Plot: option A chosen — only the interpolated curve is the main plotted geometry
        plot_3d_centerline(pts_raw, left_plot, right_plot,
                           show_frames=show_local_frames,
                           u_t=u_t_plot, u_n=u_n_plot, u_b=u_b_plot,
                           frame_step=20, frame_scale=0.05,
                           n_interp_per_segment=80)

        plot_all_engineering_charts(df_res)

    except Exception as e:
        print(f"Error: {e}")
