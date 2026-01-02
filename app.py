import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
from mpl_toolkits.mplot3d import Axes3D

# وارد کردن ماژول محاسباتی
try:
    import final1
except ImportError:
    st.error("The file final1.py was not found. Please make sure this file is located next to app.py.")
    st.stop()

# تنظیمات صفحه
st.set_page_config(page_title="Toboggan route safety analysis", layout="wide", page_icon="🎢")

# استایل CSS برای زیبایی بیشتر
st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
    }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #d1d9e6;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- توابع کمکی برای رسم در Streamlit ----------------

def create_engineering_charts(df, limits):
    t = df["t"].to_numpy()

    # محاسبهٔ حداقل مطلق برای slope_long_abs
    long_min_abs = abs(limits.get('long_slope_min', 0))

    charts_config = [
        ("v", "Speed (Kinematic)", limits['speed'], 'upper', "m/s"),
        ("radius", "Radius of Curvature", limits['radius'], 'lower', "m"),
        ("slope_long", "Longitudinal Slope (signed)", (limits.get('long_slope_min', -999), limits['long_slope']), 'range', "deg"),
        ("slope_long_abs", "Longitudinal Slope |abs|", (long_min_abs, limits['long_slope']), 'range', "deg"),
        ("slope_trans", "Transversal Slope (signed)", limits['trans_slope'], 'upper', "deg"),
        ("slope_trans_abs", "Transversal Slope |abs|", limits['trans_slope'], 'upper', "deg"),
        ("a_t", "Tangential Acceleration", limits['at'], 'upper', "m/s²"),
        ("G_force", "Lateral G-Force", 3.0, 'upper', "g"),
    ]

    # اگر تعداد چارت ها کمتر از 9 بود، محورهای اضافی را پاک می‌کنیم
    n_plots = len(charts_config)
    n_rows = 3
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 14))
    axes = axes.flatten()

    for i, (col, title, limit, mode, unit) in enumerate(charts_config):
        ax = axes[i]
        if col in df.columns:
            y = df[col].to_numpy(dtype=float)

            # جلوگیری از خطا اگر داده‌ها NaN داشته باشند
            if np.all(np.isnan(y)):
                ax.text(0.5, 0.5, "No numeric data", ha='center', va='center')
                continue

            ax.plot(t, y, linewidth=2, label=title, zorder=3)

            # آرایهٔ حد هم‌اندازه با y
            if mode == 'range':
                min_lim, max_lim = limit
                max_arr = np.full_like(y, max_lim, dtype=float)
                min_arr = np.full_like(y, min_lim, dtype=float)

                ax.axhline(max_lim, color='r', linestyle='--', linewidth=1.2, label=f"Max: {max_lim}", zorder=2)
                ax.axhline(min_lim, color='r', linestyle='--', linewidth=1.2, label=f"Min: {min_lim}", zorder=2)

                # بالاتر از ماکزیمم
                mask_high = y > max_arr
                if np.any(mask_high):
                    ax.fill_between(t, y, max_arr, where=mask_high, interpolate=True, color='red', alpha=0.35, zorder=1)
                # کمتر از مینیمم
                mask_low = y < min_arr
                if np.any(mask_low):
                    ax.fill_between(t, y, min_arr, where=mask_low, interpolate=True, color='red', alpha=0.35, zorder=1)

            else:
                # حالت‌های upper یا lower با آرایهٔ حد
                lim_arr = np.full_like(y, float(limit), dtype=float)

                if mode == 'upper':
                    ax.axhline(limit, color='r', linestyle='--', linewidth=1.5, label=f"Limit: {limit}", zorder=2)
                    mask = y > lim_arr
                    if np.any(mask):
                        ax.fill_between(t, y, lim_arr, where=mask, interpolate=True, color='red', alpha=0.35, zorder=1)

                elif mode == 'lower':
                    ax.axhline(limit, color='r', linestyle='--', linewidth=1.5, label=f"Limit: {limit}", zorder=2)
                    mask = y < lim_arr
                    if np.any(mask):
                        ax.fill_between(t, y, lim_arr, where=mask, interpolate=True, color='red', alpha=0.35, zorder=1)

            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel(unit)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right', fontsize='small')
        else:
            ax.text(0.5, 0.5, "Data Not Available", ha='center', va='center')

    # پاک کردن محورها در صورت خالی بودن
    for j in range(n_plots, n_rows * n_cols):
        fig.delaxes(axes[j])

    plt.tight_layout()
    return fig

def create_3d_plot(pts_raw, n_interp=80):
    """
    رسم سه بعدی مسیر با استفاده از تابع Catmull-Rom موجود در final1
    """
    # استفاده از تابع درون یابی final1
    pts_interp = final1.catmull_rom_spline(pts_raw, n_points_per_segment=n_interp, alpha=0.5)
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # رسم خط اصلی
    ax.plot(pts_interp[:,0], pts_interp[:,1], pts_interp[:,2], '-k', linewidth=2, label='Track Centerline')
    
    # رسم نقاط اصلی (کمرنگ)
    ax.scatter(pts_raw[:,0], pts_raw[:,1], pts_raw[:,2], c='red', s=15, alpha=0.5, label='Control Points')
    
    # نقطه شروع
    ax.scatter(pts_interp[0,0], pts_interp[0,1], pts_interp[0,2], c='green', s=100, marker='^', label='Start')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    return fig

# ---------------- Sidebar: تنظیمات ورودی ----------------
with st.sidebar:
    st.header(" Analysis settings ⚙️")
    
    st.markdown("### (Thresholds)🚦")
    speed_lim = st.number_input("Speed limit (m/s)", value=11.11, step=0.1)
    rad_min = st.number_input("Min Radius (m)", value=9.0, step=0.1, help="Radius < 5.7\N{DEGREE SIGN}")
    slope_long_max = st.number_input("Max Long. Slope (°) ", value=35.0, step=1.0, help="Long. slope < 11.9\N{DEGREE SIGN}")
    slope_long_min = st.number_input("Min Long. Slope (°)", value=-35.0, step=1.0, help="3.5\N{DEGREE SIGN} < Long. slope")
    slope_trans_max = st.number_input("Max Trans. Slope (°) ", value=25.0, step=1.0, help="Trans. slope < 5.7\N{DEGREE SIGN}")
    at_max = st.number_input("Max Tangential Acc (m/s²)", value=3.0, step=0.1)
    
    st.markdown("---")
    st.markdown("### Geometry settings 📐")
    smooth_w = st.slider("Smoothing Window", 5, 51, 21, step=2, help="Averaging window for derivatives")
    width_val = st.number_input("Track Width (m)", value=1.0, step=0.1)
    
    st.markdown("---")
    run_btn = st.button("Run analysis 🚀", type="primary")

# ---------------- بدنه اصلی برنامه ----------------
st.title("Track Safety Analyze 🎢")
st.markdown("Toboggan track safety and geometry analysis software")

uploaded_file = st.file_uploader("Upload path geometry file(.xlsx or .csv)", type=["xlsx", "csv"])

# کش کردن تابع محاسباتی برای جلوگیری از اجرای تکراری
@st.cache_data
def run_calculations(file_path, width, window):
    # خواندن فایل
    if file_path.endswith(".xlsx"):
        df_in = pd.read_excel(file_path)
    else:
        df_in = pd.read_csv(file_path)
    
    # استخراج نقاط
    pts_raw = df_in[['X', 'Y', 'Z']].to_numpy(dtype=float)
    
    # اجرای تابع اصلی final1
    # نکته: ما از تابع compute_geometry_local شما استفاده می‌کنیم
    df_res, left, right, ut, un, un_g, un_f, ub = final1.compute_geometry_local(
        pts_raw, width=width, smooth_window=window
    )
    return df_res, pts_raw

if uploaded_file is not None:
    # ذخیره فایل موقت برای پردازش
    suffix = ".xlsx" if uploaded_file.name.endswith("xlsx") else ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    if run_btn:
        with st.spinner('Calculating ...'):
            try:
                # 1. انجام محاسبات
                df_results, raw_points = run_calculations(tmp_path, width_val, int(smooth_w))
                
                # 2. اعمال پرچم‌ها (Flags) بر اساس تنظیمات Sidebar (نه هاردکد شده‌های final1)
                # کپی می‌کنیم تا df اصلی کش شده تغییر نکند
                df_display = df_results.copy()
                
                # حداقل مطلق برای بررسی روی slope_long_abs
                slope_long_min_abs = abs(slope_long_min)

                df_display["flag_speed"] = df_display["v"] > speed_lim
                df_display["flag_radius"] = df_display["radius"] < rad_min
                df_display["flag_slope_long"] = (df_display["slope_long"] > slope_long_max) | (df_display["slope_long"] < slope_long_min)
                df_display["flag_slope_long_abs"] = (df_display["slope_long_abs"] > slope_long_max) | (df_display["slope_long_abs"] < slope_long_min_abs)
                df_display["flag_slope_trans"] = df_display["slope_trans_abs"] > slope_trans_max
                df_display["flag_at"] = np.abs(df_display["a_t"]) > at_max


                
                # محاسبه تعداد خطاها
                n_speed = df_display["flag_speed"].sum()
                n_rad = df_display["flag_radius"].sum()
                n_slope = df_display["flag_slope_long"].sum() + df_display["flag_slope_trans"].sum()
                
                st.success("The analysis has been successfully completed.")
                
                # 3. نمایش KPI ها
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("points of track", len(df_display))
                col2.metric("Speed Violation", f"{n_speed}", delta="-danger" if n_speed > 0 else "safe", delta_color="inverse")
                col3.metric("Slope violation", f"{n_rad}", delta="-danger" if n_rad > 0 else "safe", delta_color="inverse")
                col4.metric("Acceleration violation", f"{n_slope}", delta="-danger" if n_slope > 0 else "safe", delta_color="inverse")
                
                st.divider()
                
                # 4. تب‌ بندی خروجی‌ها
                tab1, tab2, tab3, tab4 = st.tabs(["Engineering Charts 📊", "3D View 🗺", "Data Table 📄", "Error Report ⚠️"])
                
                limits_dict = {
                    'speed': speed_lim,
                    'radius': rad_min,
                    'long_slope': slope_long_max,
                    'long_slope_min': slope_long_min,
                    'trans_slope': slope_trans_max,
                    'at': at_max
                }

                with tab1:
                    st.subheader("Engineering Charts")
                    fig_eng = create_engineering_charts(df_display, limits_dict)
                    st.pyplot(fig_eng)

                with tab2:
                    st.subheader("3D Geometry View (Interpolated)")
                    fig_3d = create_3d_plot(raw_points, n_interp=50)
                    st.pyplot(fig_3d)

                with tab3:
                    st.subheader("Numerical Output Table")
                    st.dataframe(
                        df_display.style.background_gradient(
                            cmap="Reds",
                            subset=["v", "G_force"]
                        ),
                        height=400
                    )

                    # Download button
                    csv = df_display.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download CSV Results",
                        data=csv,
                        file_name='Track_Analysis_Results.csv',
                        mime='text/csv',
                    )

                
                    with tab4:
                        st.subheader("Violation Points")

                        if n_speed + n_rad + n_slope == 0:
                            st.success("No violations detected relative to the defined limits.")
                        else:
                            st.error("The following items exceed the allowed thresholds:")

                            if df_display["flag_slope_long_abs"].any():
                                st.write("**Longitudinal slope |abs| Violations:**")
                                st.write("Greater than max:")
                                st.dataframe(df_display[df_display["slope_long_abs"] > slope_long_max][["t","X","Y","Z","slope_long_abs"]])
                                st.write("Less than min (abs):")
                                st.dataframe(df_display[df_display["slope_long_abs"] < slope_long_min_abs][["t","X","Y","Z","slope_long_abs"]])


                            if n_speed > 0:
                                st.write("**Speed Violations:**")
                                st.dataframe(df_display[df_display["flag_speed"]][["t", "X", "Y", "Z", "v"]])

                            if n_rad > 0:
                                st.write("**Curvature Radius Violations:**")
                                st.dataframe(df_display[df_display["flag_radius"]][["t", "X", "Y", "Z", "radius"]])

            except Exception as e:
                st.error(f"Error during computation: {e}")
                # For detailed debugging
                import traceback
                st.text(traceback.format_exc())

    else:
        st.info("File uploaded. Click 'Run Analysis' in the left menu to view the results.")

else:
    st.info("Please upload an Excel or CSV file containing the columns X, Y, Z.")

# پاکسازی فایل موقت در پایان (اختیاری)
if 'tmp_path' in locals() and os.path.exists(tmp_path):
    os.remove(tmp_path)
