"""
HỆ THỐNG CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN - TÌM KIẾM ẢNH CHAI RƯỢU TƯƠNG ĐỒNG
Giao diện Demo trực quan bằng Streamlit (Web Application)

Chức năng chính:
1. Tìm kiếm ảnh tương đồng theo nội dung (CBIR):
   - Upload ảnh mới hoặc chọn nhanh từ danh mục mẫu.
   - Trực quan hóa toàn bộ kết quả trung gian: Bounding Box, Mặt nạ nhị phân, Đồ thị GCH, RCH, TP, LBP.
   - Hiển thị Top 5 ảnh giống nhất với % tương đồng và chi tiết điểm số từng đặc trưng.
   - Cho phép tinh chỉnh linh hoạt trọng số của 4 bộ đặc trưng (Màu sắc, Bố cục, Dáng chai, Hoa văn nhãn).
2. Quản trị và khám phá CSDL SQLite (735 ảnh).
3. Đánh giá thực nghiệm hiệu năng và độ chính xác (Precision@K, Latency).
"""

import os
import sys
import time
import glob
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

# Thiết lập đường dẫn import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from database import WineDatabase
from feature_extractor import extract_all_features
from preprocessor import get_bottle_regions, segment_bottle
from search_engine import WineSearchEngine
from cbir_config import (CONFIG_ID, HSV_BINS, COLOR_BINS, RCH_REGIONS, TP_SLICES,
                         LBP_LOWER_FRACTION, DEFAULT_WEIGHTS, FEATURE_DIMS)

# Cấu hình trang Streamlit
st.set_page_config(
    page_title="CBIR - Hệ CSDL Tìm Kiếm Ảnh Chai Rượu",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Đường dẫn CSDL và thư mục ảnh
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine_database.db")
IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wine_images")


def get_db_mtime():
    """Lấy thời gian sửa đổi gần nhất của file DB làm cache key."""
    return os.path.getmtime(DB_PATH) if os.path.exists(DB_PATH) else 0.0


@st.cache_resource
def _load_search_engine(db_mtime):
    """Khởi tạo và cache Search Engine theo timestamp của file DB."""
    if not os.path.exists(DB_PATH):
        return None
    return WineSearchEngine(db_path=DB_PATH)


def get_search_engine():
    """Lấy Search Engine từ cache; tự động reload khi DB thay đổi."""
    try:
        engine = _load_search_engine(get_db_mtime())
    except ValueError as error:
        st.error(str(error))
        return None
    if engine is None:
        st.error(f"Không tìm thấy file CSDL tại: {DB_PATH}. Vui lòng chạy build_database.py trước!")
    return engine


def draw_bounding_box_and_regions(img_bgr, bbox, regions):
    """Vẽ bounding box và các dải ngang đúng cấu hình đang dùng."""
    vis_img = img_bgr.copy()
    xmin, ymin, xmax, ymax = bbox
    
    # Khung bao chai (Màu xanh lá)
    cv2.rectangle(vis_img, (xmin, ymin), (xmax, ymax), (0, 200, 0), 2)
    for boundary in regions['boundaries'][1:-1]:
        cv2.line(vis_img, (xmin, boundary), (xmax, boundary), (255, 120, 0), 2)
    
    # Chữ chú thích các vùng
    for number, (start, stop) in enumerate(regions['ranges'], 1):
        cv2.putText(vis_img, f"Vung {number}", (xmin + 5, start + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    
    return cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)


def plot_feature_visualizations(q_feat):
    """Vẽ đồ thị minh họa 4 bộ đặc trưng trung gian."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. GCH (128 bin)
    axes[0, 0].bar(range(COLOR_BINS), q_feat['gch'], color='#e74c3c', width=1.0)
    axes[0, 0].set_title(f"1. Global Color Histogram - GCH ({COLOR_BINS} bin)", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel(f"Chỉ số Bin màu HSV ({HSV_BINS[0]}x{HSV_BINS[1]}x{HSV_BINS[2]})", fontsize=9)
    axes[0, 0].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[0, 0].set_xlim(0, COLOR_BINS-1)
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)

    # 2. RCH: mỗi vùng có một đường histogram riêng.
    rch = q_feat['rch']
    for region in range(RCH_REGIONS):
        start = region * COLOR_BINS
        axes[0, 1].plot(range(COLOR_BINS), rch[start:start+COLOR_BINS], label=f"Vùng {region+1}", lw=1.5)
    axes[0, 1].set_title(f"2. Regional Color Histogram - RCH ({RCH_REGIONS} vùng)", fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Chỉ số Bin HSV trong từng vùng", fontsize=9)
    axes[0, 1].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)

    # 3. TP: số điểm vẽ bằng số lát thực tế.
    tp = q_feat['tp']
    # Vẽ dáng chai đối xứng hai bên đường trục giữa để trực quan như hình dáng chai thật!
    slices_y = np.linspace(0, 1, len(tp))
    axes[1, 0].plot(tp / 2, slices_y, color='#8e44ad', lw=2, label="Biên phải")
    axes[1, 0].plot(-tp / 2, slices_y, color='#8e44ad', lw=2, label="Biên trái")
    axes[1, 0].fill_betweenx(slices_y, -tp / 2, tp / 2, color='#9b59b6', alpha=0.35)
    axes[1, 0].invert_yaxis()  # Đỉnh chai ở trên, đáy chai ở dưới
    axes[1, 0].set_title(f"3. Thickness Profile - TP ({len(tp)} lát cắt)", fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel("Tỷ lệ chiều rộng tương đối (w_i / Hb)", fontsize=9)
    axes[1, 0].set_ylabel("Vị trí dọc từ nắp -> đáy (chuẩn hóa 0-1)", fontsize=9)
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)

    # 4. LBP (256 bin kết cấu nhãn)
    axes[1, 1].plot(range(256), q_feat['lbp'], color='#2c3e50', lw=1.2)
    axes[1, 1].fill_between(range(256), q_feat['lbp'], color='#34495e', alpha=0.3)
    axes[1, 1].set_title("4. Local Binary Pattern - LBP (256 bin, nửa dưới chai)", fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel("Mã kết cấu LBP (0 - 255)", fontsize=9)
    axes[1, 1].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)

    fig.tight_layout()
    return fig


def load_experiment_result():
    """Đọc dòng C03451 đã chạy thật; bỏ qua nếu tham số trong bảng không khớp."""
    path = os.path.join(os.path.dirname(__file__), '..', 'cbir_experiment', 'output', 'summary.csv')
    try:
        with open(path, encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file):
                if row['config_id'] != CONFIG_ID:
                    continue
                expected = {'gch_h': HSV_BINS[0], 'gch_s': HSV_BINS[1], 'gch_v': HSV_BINS[2],
                            'rch_h': HSV_BINS[0], 'rch_s': HSV_BINS[1], 'rch_v': HSV_BINS[2],
                            'rch_regions': RCH_REGIONS, 'tp_slices': TP_SLICES,
                            'lbp_fraction': f'{LBP_LOWER_FRACTION[0]}/{LBP_LOWER_FRACTION[1]}'}
                if any(str(row[key]) != str(value) for key, value in expected.items()):
                    return None
                if any(not np.isclose(float(row[f'w_{name}']), value) for name, value in DEFAULT_WEIGHTS.items()):
                    return None
                return row
    except (OSError, KeyError, ValueError):
        pass
    return None


def main():
    # Tiêu đề giao diện
    st.markdown("""
    <div style="background: linear-gradient(135deg, #4a0e17 0%, #721c24 100%); padding: 20px; border-radius: 12px; color: white; margin-bottom: 20px;">
        <h1 style="margin: 0; color: #fff; font-size: 28px;">🍷 HỆ CSDL LƯU TRỮ VÀ TÌM KIẾM ẢNH CHAI RƯỢU</h1>
        <p style="margin: 5px 0 0 0; color: #f8d7da; font-size: 14px;">
            Môn học: Cơ sở dữ liệu Đa phương tiện | GV: TS. Nguyễn Đình Hóa | Nhóm thực hiện: Nhóm 26 - Lớp 01
        </p>
    </div>
    """, unsafe_allow_html=True)

    engine = get_search_engine()
    if engine is None:
        st.stop()

    # Thanh Sidebar cấu hình
    with st.sidebar:
        st.header("⚙️ Cấu hình hệ thống")
        st.caption(f"{CONFIG_ID} · RCH {RCH_REGIONS} vùng · TP {TP_SLICES} lát · LBP nửa dưới")
        st.markdown("**Trọng số kết hợp đa đặc trưng:**")
        w_rch = st.slider("1. Bố cục màu theo vùng (RCH)", 0.0, 1.0, DEFAULT_WEIGHTS['rch'], 0.05,
                          key=f'{CONFIG_ID}_rch', help="So khớp phân bố màu trên bốn vùng chiều cao chai.")
        w_tp = st.slider("2. Biên dạng dáng chai (TP)", 0.0, 1.0, DEFAULT_WEIGHTS['tp'], 0.05,
                         key=f'{CONFIG_ID}_tp', help="So khớp dáng chai qua 64 lát cắt ngang.")
        w_lbp = st.slider("3. Kết cấu họa tiết nhãn (LBP)", 0.0, 1.0, DEFAULT_WEIGHTS['lbp'], 0.05,
                          key=f'{CONFIG_ID}_lbp', help="So khớp kết cấu của nửa dưới chai.")
        w_gch = st.slider("4. Màu sắc tổng thể (GCH)", 0.0, 1.0, DEFAULT_WEIGHTS['gch'], 0.05,
                          key=f'{CONFIG_ID}_gch', help="Mặc định bằng 0 trong C03451; có thể tăng để thử thêm màu toàn cục.")

        total_weight = w_gch + w_rch + w_tp + w_lbp
        if total_weight == 0:
            st.warning("Vui lòng chọn ít nhất một trọng số > 0!")
            w_rch = 1.0
            total_weight = 1.0

        st.caption(f"📊 Tổng trọng số: {total_weight:.2f} (Hệ thống tự động chuẩn hóa về 100%)")
        
        st.markdown("---")
        top_k = st.number_input("Số lượng kết quả cần lấy (Top K)", min_value=1, max_value=20, value=5, step=1)
        st.caption("Mặc định: 5 ảnh theo đúng yêu cầu đề bài.")

        st.markdown("---")
        if st.button("🔄 Làm mới CSDL (Reload Index)", use_container_width=True):
            st.cache_resource.clear()
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    # 3 Tab điều hướng
    tab1, tab2, tab3 = st.tabs(["🔍 Tìm kiếm ảnh tương đồng (Query)", "🗄️ Khám phá Cơ sở dữ liệu", "📈 Đánh giá hiệu năng"])

    # =========================================================================
    # TAB 1: TÌM KIẾM ẢNH TƯƠNG ĐỒNG
    # =========================================================================
    with tab1:
        col_input_left, col_input_right = st.columns([1, 1])

        with col_input_left:
            input_source = st.radio("Chọn nguồn ảnh đầu vào:", 
                                    ["Chọn ảnh mẫu có sẵn trong CSDL", "Tải ảnh từ máy tính (Upload JPG/PNG)"],
                                    horizontal=True)

        query_img_bgr = None
        query_filename = None
        query_payload = None
        query_id = None

        if input_source == "Chọn ảnh mẫu có sẵn trong CSDL":
            with col_input_right:
                # Lọc theo danh mục để dễ chọn
                categories = ['Champagne', 'Port', 'Sherry', 'Spark', 'White wine']
                selected_cat = st.selectbox("Chọn dòng rượu:", categories)
                
                cat_dir = os.path.join(IMAGES_DIR, selected_cat)
                sample_files = sorted(glob.glob(os.path.join(cat_dir, "*.jpg")))
                sample_names = [os.path.basename(f) for f in sample_files]
                
                if sample_names:
                    selected_file = st.selectbox("Chọn file ảnh:", sample_names, index=0)
                    chosen_path = os.path.join(cat_dir, selected_file)
                    query_img_bgr = cv2.imread(chosen_path)
                    query_filename = selected_file
                    query_id = f"sample::{selected_cat}::{selected_file}"

                    # Tra cứu trực tiếp vector đặc trưng đã nạp sẵn từ CSDL theo (category, filename)
                    sample_feat = engine.get_sample_features(category=selected_cat, filename=selected_file)
                    if sample_feat is not None:
                        mask, bbox = segment_bottle(query_img_bgr)
                        sample_feat['prep'] = {
                            'image_bgr': query_img_bgr,
                            'mask': mask,
                            'bbox': sample_feat['bbox'],
                            'regions': get_bottle_regions(sample_feat['bbox'])
                        }
                        query_payload = sample_feat
                    else:
                        query_payload = query_img_bgr
        else:
            with col_input_right:
                uploaded_file = st.file_uploader("Tải lên file ảnh chai rượu (JPG, PNG):", type=["jpg", "jpeg", "png"])
                if uploaded_file is not None:
                    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                    query_img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    query_filename = uploaded_file.name
                    query_id = f"upload::{uploaded_file.name}::{uploaded_file.size}"
                    query_payload = query_img_bgr

        if query_img_bgr is not None and query_payload is not None:
            weights_dict = {'gch': w_gch, 'rch': w_rch, 'tp': w_tp, 'lbp': w_lbp}
            weights_key = (round(w_gch, 3), round(w_rch, 3), round(w_tp, 3), round(w_lbp, 3))
            current_query_key = (CONFIG_ID, get_db_mtime(), input_source, query_id, weights_key, int(top_k))

            # Nút thực hiện tìm kiếm
            col_btn, col_info = st.columns([1, 3])
            with col_btn:
                btn_search = st.button("🚀 BẮT ĐẦU TÌM KIẾM", type="primary", use_container_width=True)

            trigger_search = (
                btn_search or 
                ('last_query_key' not in st.session_state) or 
                (st.session_state.get('last_query_key') != current_query_key)
            )

            if trigger_search:
                with st.spinner("Đang tìm kiếm ảnh tương đồng..."):
                    # Tìm kiếm (nếu là ảnh có sẵn trong CSDL, loại trừ chính nó để kiểm tra tính tổng quát)
                    exclude = query_filename if (input_source == "Chọn ảnh mẫu có sẵn trong CSDL") else None
                    search_res = engine.search(query_payload, weights=weights_dict, top_k=top_k, exclude_filename=exclude)
                    st.session_state['last_query_key'] = current_query_key
                    st.session_state['last_search_res'] = search_res
                    st.session_state['last_query_filename'] = query_filename

            if 'last_search_res' in st.session_state:
                search_res = st.session_state['last_search_res']
                q_feat = search_res['query_features']
                prep = q_feat['prep']
                results = search_res['results']

                matrix_time_val = search_res.get('matrix_time_ms', 0.0)
                calc_time_val = search_res.get('calc_time_ms', 0.0)
                st.success(
                    f"✅ Hoàn thành truy vấn trong **{search_res['total_time_ms']:.2f} ms** "
                    f"(So khớp ma trận: **{matrix_time_val:.2f} ms** | "
                    f"Xếp hạng & lọc kết quả: **{calc_time_val:.2f} ms** trên {len(engine.metadata)} ảnh)!"
                )

                # -------------------------------------------------------------
                # Phần A: Hiển thị ảnh truy vấn và các kết quả trung gian
                # -------------------------------------------------------------
                st.subheader("1. Ảnh truy vấn và Minh họa Kết quả Trung gian (Yêu cầu 4.b)")
                
                col_q1, col_q2, col_q3 = st.columns([1, 1, 1.5])
                with col_q1:
                    st.image(cv2.cvtColor(prep['image_bgr'], cv2.COLOR_BGR2RGB), 
                             caption=f"Ảnh gốc: {query_filename} ({prep['image_bgr'].shape[1]}x{prep['image_bgr'].shape[0]} px)",
                             use_container_width=True)
                with col_q2:
                    annotated_img = draw_bounding_box_and_regions(prep['image_bgr'], prep['bbox'], prep['regions'])
                    st.image(annotated_img, 
                             caption=f"Bounding Box & {RCH_REGIONS} dải phân vùng chiều cao",
                             use_container_width=True)
                with col_q3:
                    st.image(prep['mask'] * 255, 
                             caption=f"Mặt nạ nhị phân tách đối tượng M(x, y) ({q_feat['bottle_pixels']} pixels)", 
                             use_container_width=True)
                    ranges_text = ', '.join(f"Vùng {i}: `{start}..{stop-1}`" for i, (start, stop)
                                            in enumerate(prep['regions']['ranges'], 1))
                    st.markdown(f"""
                    - **Bounding Box B:** `({prep['bbox'][0]}, {prep['bbox'][1]}) -> ({prep['bbox'][2]}, {prep['bbox'][3]})`
                    - **Kích thước chai:** $W_b = {prep['regions']['wb']}$ px, $H_b = {prep['regions']['hb']}$ px
                    - **Ranh giới {RCH_REGIONS} dải ngang:** {ranges_text}
                    - **Vùng lấy LBP:** nửa dưới chai.
                    """)

                # Trực quan hóa 4 đồ thị đặc trưng
                st.markdown("##### 📊 Trực quan hóa 4 bộ đặc trưng của ảnh truy vấn:")
                fig = plot_feature_visualizations(q_feat)
                st.pyplot(fig)
                plt.close(fig)

                # -------------------------------------------------------------
                # Phần B: Hiển thị Top-5 ảnh tương đồng nhất
                # -------------------------------------------------------------
                st.markdown("---")
                st.subheader(f"2. Danh sách Top {len(results)} ảnh tương đồng nhất (Xếp thứ tự giảm dần)")

                cols = st.columns(len(results))
                for i, res in enumerate(results):
                    with cols[i]:
                        # Đọc ảnh kết quả
                        img_path = res['filepath']
                        if not os.path.exists(img_path):
                            # Thử đường dẫn tương đối từ code
                            img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), res['filepath'])
                            if not os.path.exists(img_path):
                                img_path = os.path.join(IMAGES_DIR, res['category'], res['filename'])

                        if os.path.exists(img_path):
                            img_match = Image.open(img_path)
                            st.image(img_match, use_container_width=True)
                        else:
                            st.error("Không tìm thấy ảnh")

                        # Thông tin xếp hạng và điểm số
                        badge_color = "#28a745" if res['similarity_percent'] >= 75 else "#ffc107" if res['similarity_percent'] >= 65 else "#6c757d"
                        st.markdown(f"""
                        <div style="text-align: center; border: 1px solid #ddd; border-radius: 8px; padding: 8px; background-color: #fdfdfd;">
                            <h4 style="margin: 0; color: #721c24;">Hạng #{i+1}</h4>
                            <span style="background-color: {badge_color}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 13px; font-weight: bold;">
                                {res['similarity_percent']}%
                            </span>
                            <p style="margin: 5px 0 0 0; font-size: 12px; font-weight: bold;">{res['filename']}</p>
                            <p style="margin: 0; font-size: 11px; color: #555;">Dòng: <i>{res['category']}</i></p>
                        </div>
                        """, unsafe_allow_html=True)

                        with st.expander("Chi tiết điểm:", expanded=False):
                            st.write(f"- 🎨 Màu tổng thể (GCH): `{res['score_gch']:.3f}`")
                            st.write(f"- 🗺️ Màu {RCH_REGIONS} vùng (RCH): `{res['score_rch']:.3f}`")
                            st.write(f"- 📐 Dáng chai (TP): `{res['score_tp']:.3f}`")
                            st.write(f"- 🏷️ Kết cấu nhãn (LBP): `{res['score_lbp']:.3f}`")

        else:
            st.info("👈 Hãy chọn một ảnh mẫu hoặc tải ảnh lên để bắt đầu tìm kiếm.")

    # =========================================================================
    # TAB 2: KHÁM PHÁ CƠ SỞ DỮ LIỆU
    # =========================================================================
    with tab2:
        st.subheader("🗄️ Quản trị và Thống kê Cơ sở Dữ liệu Đặc trưng")
        db = WineDatabase(DB_PATH)
        stats = db.get_statistics()

        col_st1, col_st2, col_st3 = st.columns(3)
        col_st1.metric("Tổng số ảnh", f"{stats['total_images']} ảnh")
        col_st2.metric("Số bản ghi đặc trưng", f"{stats['total_features']} vectors")
        col_st3.metric("Số danh mục rượu", f"{len(stats['category_counts'])} loại")

        col_chart, col_tbl = st.columns([1, 1])
        with col_chart:
            st.markdown("##### Phân bố số lượng ảnh theo dòng rượu:")
            cat_names = [r['category'] for r in stats['category_counts']]
            cat_counts = [r['count'] for r in stats['category_counts']]
            fig_bar, ax_bar = plt.subplots(figsize=(6, 4))
            bars = ax_bar.bar(cat_names, cat_counts, color=['#8e44ad', '#3498db', '#e67e22', '#2ecc71', '#e74c3c'])
            ax_bar.set_ylabel("Số lượng ảnh")
            for bar in bars:
                height = bar.get_height()
                ax_bar.annotate(f'{height}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3), textcoords="offset points",
                                ha='center', va='bottom', fontsize=9, fontweight='bold')
            st.pyplot(fig_bar)

        with col_tbl:
            st.markdown("##### Cấu trúc Schema các bảng trong CSDL SQLite:")
            st.code(f"""
-- 1. Bảng danh mục
CREATE TABLE categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    description TEXT
);

-- 2. Bảng ảnh & metadata
CREATE TABLE images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category_id INTEGER REFERENCES categories(id),
    filename TEXT UNIQUE NOT NULL,
    filepath TEXT NOT NULL,
    width INTEGER, height INTEGER,
    bbox_xmin INTEGER, bbox_ymin INTEGER,
    bbox_xmax INTEGER, bbox_ymax INTEGER,
    bottle_pixels INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. Bảng vector đặc trưng
CREATE TABLE features (
    image_id INTEGER PRIMARY KEY REFERENCES images(id),
    gch_blob BLOB NOT NULL, -- {FEATURE_DIMS['gch']} float32
    rch_blob BLOB NOT NULL, -- {FEATURE_DIMS['rch']} float32
    tp_blob BLOB NOT NULL,  -- {FEATURE_DIMS['tp']} float32
    lbp_blob BLOB NOT NULL  -- 256 float32
);
            """, language="sql")

    # =========================================================================
    # TAB 3: ĐÁNH GIÁ HIỆU NĂNG
    # =========================================================================
    with tab3:
        st.subheader(f"📈 Kết quả thực nghiệm đã lưu cho {CONFIG_ID}")
        row = load_experiment_result()
        if row is None:
            st.info("Chưa có bảng kết quả khớp cấu hình hiện tại. Chạy cbir_experiment/run.py để tạo bảng.")
        else:
            st.table({
                'Cấu hình': [CONFIG_ID], 'Hạng': [int(row['rank'])],
                'nDCG@5': [f"{float(row['ndcg_at_5']):.4f}"],
                'P@5': [f"{float(row['precision_at_5']):.2%}"],
                'P@10': [f"{float(row['precision_at_10']):.2%}"],
                'P@20': [f"{float(row['precision_at_20']):.2%}"],
            })
            st.caption("Nguồn: cbir_experiment/output/summary.csv; so sánh trên cùng 100 truy vấn với điểm tham chiếu AI tạm thời.")
            st.write("Bảng trên thuộc cấu hình mặc định C03451. Thay thanh trượt sẽ thay kết quả tìm kiếm hiện tại; bảng thực nghiệm đã lưu giữ nguyên.")


if __name__ == "__main__":
    main()

