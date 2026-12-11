import os
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessor import preprocess_image
from search_engine import WineSearchEngine
from cbir_config import load_config, feature_dimensions, config_key, PROJECT_DIR

st.set_page_config(
    page_title="CBIR - Hệ CSDL Tìm Kiếm Ảnh Chai Rượu",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine_database.db")


def get_db_mtime():
    path = Path(DB_PATH)
    return path.stat().st_mtime_ns if path.exists() else 0


@st.cache_resource
def _load_search_engine(config, db_mtime):
    return WineSearchEngine(db_path=DB_PATH, config=config)


def get_search_engine(config):
    try:
        with st.spinner('Đang đọc dữ liệu đã cập nhật...'):
            engine = _load_search_engine(config, get_db_mtime())
    except (ValueError, OSError) as error:
        st.error(str(error))
        return None
    if engine is None:
        st.error(f"Chưa tạo được CSDL tại: {DB_PATH}. Hãy chạy cap_nhat_du_lieu.bat.")
    return engine


def draw_bounding_box_and_regions(img_bgr, bbox, regions):
    vis_img = img_bgr.copy()
    xmin, ymin, xmax, ymax = bbox

    cv2.rectangle(vis_img, (xmin, ymin), (xmax, ymax), (0, 200, 0), 2)
    for boundary in regions['boundaries'][1:-1]:
        cv2.line(vis_img, (xmin, boundary), (xmax, boundary), (255, 120, 0), 2)

    for number, (start, stop) in enumerate(regions['ranges'], 1):
        cv2.putText(vis_img, f"Vung {number}", (xmin + 5, start + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    return cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)


def plot_feature_visualizations(q_feat, config):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)
    dimensions = feature_dimensions(config)
    gch_bins = config['features']['gch']['hsv_bins']
    rch_regions = config['features']['rch']['regions']
    rch_bins = dimensions['rch'] // rch_regions
    lbp_fraction = config['features']['lbp']['lower_fraction']

    axes[0, 0].bar(range(dimensions['gch']), q_feat['gch'], color='#e74c3c', width=1.0)
    axes[0, 0].set_title(f"1. Global Color Histogram - GCH ({dimensions['gch']} bin)", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel(f"Chỉ số Bin HSV ({gch_bins[0]}x{gch_bins[1]}x{gch_bins[2]})", fontsize=9)
    axes[0, 0].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[0, 0].set_xlim(0, dimensions['gch']-1)
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)

    rch = q_feat['rch']
    for region in range(rch_regions):
        start = region * rch_bins
        axes[0, 1].plot(range(rch_bins), rch[start:start+rch_bins], label=f"Vùng {region+1}", lw=1.5)
    axes[0, 1].set_title(f"2. Regional Color Histogram - RCH ({rch_regions} vùng)", fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Chỉ số Bin HSV trong từng vùng", fontsize=9)
    axes[0, 1].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)

    tp = q_feat['tp']
    slices_y = np.linspace(0, 1, len(tp))
    axes[1, 0].plot(tp / 2, slices_y, color='#8e44ad', lw=2, label="Biên phải")
    axes[1, 0].plot(-tp / 2, slices_y, color='#8e44ad', lw=2, label="Biên trái")
    axes[1, 0].fill_betweenx(slices_y, -tp / 2, tp / 2, color='#9b59b6', alpha=0.35)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title(f"3. Thickness Profile - TP ({len(tp)} lát cắt)", fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel("Tỷ lệ chiều rộng tương đối (w_i / Hb)", fontsize=9)
    axes[1, 0].set_ylabel("Vị trí dọc từ nắp -> đáy (chuẩn hóa 0-1)", fontsize=9)
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)

    axes[1, 1].plot(range(256), q_feat['lbp'], color='#2c3e50', lw=1.2)
    axes[1, 1].fill_between(range(256), q_feat['lbp'], color='#34495e', alpha=0.3)
    axes[1, 1].set_title(f"4. LBP (256 bin, {lbp_fraction[0]}/{lbp_fraction[1]} phần dưới chai)", fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel("Mã kết cấu LBP (0 - 255)", fontsize=9)
    axes[1, 1].set_ylabel("Tần suất chuẩn hóa", fontsize=9)
    axes[1, 1].set_xlim(0, 255)
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)

    fig.tight_layout()
    return fig


def main():
    try:
        config = load_config()
    except ValueError as error:
        st.error(str(error))
        st.stop()
    dimensions = feature_dimensions(config)
    rch_regions = config['features']['rch']['regions']
    fraction = config['features']['lbp']['lower_fraction']
    widget_key = config_key(config)

    engine = get_search_engine(config)
    if engine is None:
        st.stop()

    with st.sidebar:
        st.header("Cấu hình hệ thống")
        st.caption(f"{config['name']} · RCH {rch_regions} vùng · TP {dimensions['tp']} lát · LBP {fraction[0]}/{fraction[1]} phần dưới")
        st.markdown("**Trọng số kết hợp đa đặc trưng:**")
        w_rch = st.number_input("1. Bố cục màu theo vùng (RCH)", 0.0, 1.0, float(config['weights']['rch']), 0.01,
                                key=f'{widget_key}_rch', format='%.4f')
        w_tp = st.number_input("2. Biên dạng dáng chai (TP)", 0.0, 1.0, float(config['weights']['tp']), 0.01,
                               key=f'{widget_key}_tp', format='%.4f')
        w_lbp = st.number_input("3. Kết cấu họa tiết nhãn (LBP)", 0.0, 1.0, float(config['weights']['lbp']), 0.01,
                                key=f'{widget_key}_lbp', format='%.4f')
        w_gch = st.number_input("4. Màu sắc tổng thể (GCH)", 0.0, 1.0, float(config['weights']['gch']), 0.01,
                                key=f'{widget_key}_gch', format='%.4f')

        total_weight = w_gch + w_rch + w_tp + w_lbp
        if min(w_gch, w_rch, w_tp, w_lbp) <= 0:
            st.warning('Cả bốn trọng số phải lớn hơn 0.')
            st.stop()

        st.caption(f"📊 Tổng trọng số: {total_weight:.2f} (Hệ thống tự động chuẩn hóa về 100%)")

        st.markdown("---")
        top_k = st.number_input("Số lượng kết quả cần lấy (Top K)", min_value=1, max_value=20,
                                value=config['search']['top_k'], step=1, key=f'{widget_key}_top_k')
        st.caption("Mặc định: 5 ảnh theo đúng yêu cầu đề bài.")
        st.caption("Sau khi đổi ảnh hoặc cấu hình, chạy cap_nhat_du_lieu.bat rồi nạp lại dữ liệu.")

        st.markdown("---")
        if st.button("🔄 Nạp lại dữ liệu đã cập nhật", use_container_width=True):
            st.cache_resource.clear()
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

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
            sample_names = sorted(item['filename'] for item in engine.metadata)

            if sample_names:
                selected_file = st.selectbox("Chọn file ảnh:", sample_names, index=0)
                sample_feat = engine.get_sample_features(filename=selected_file)
                chosen_path = PROJECT_DIR / sample_feat['filepath']
                query_img_bgr = cv2.imdecode(np.frombuffer(chosen_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                query_filename = selected_file
                query_id = f"sample::{selected_file}"

                if sample_feat is not None:
                    sample_feat['prep'] = preprocess_image(query_img_bgr, config)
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
        current_query_key = (widget_key, get_db_mtime(), input_source, query_id, weights_key, int(top_k))

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            btn_search = st.button("BẮT ĐẦU TÌM KIẾM", type="primary", use_container_width=True)

        trigger_search = (
            btn_search or
            ('last_query_key' not in st.session_state) or
            (st.session_state.get('last_query_key') != current_query_key)
        )

        if trigger_search:
            with st.spinner("Đang tìm kiếm ảnh tương đồng..."):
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
                f"(Chọn cụm và đọc CSDL: **{search_res.get('retrieval_time_ms', 0):.2f} ms** | "
                f"Tính điểm và xếp hạng: **{calc_time_val:.2f} ms** | "
                f"Chấm **{search_res.get('candidate_count', len(engine.metadata))}/{len(engine.metadata)} ảnh**, "
                f"chọn {len(search_res.get('selected_clusters', []))} cụm)!"
            )

            st.subheader("1. Ảnh truy vấn và Minh họa Kết quả Trung gian")

            col_q1, col_q2, col_q3 = st.columns([1, 1, 1.5])
            with col_q1:
                st.image(cv2.cvtColor(prep['image_bgr'], cv2.COLOR_BGR2RGB),
                         caption=f"Ảnh gốc: {query_filename} ({prep['image_bgr'].shape[1]}x{prep['image_bgr'].shape[0]} px)",
                         use_container_width=True)
            with col_q2:
                annotated_img = draw_bounding_box_and_regions(prep['image_bgr'], prep['bbox'], prep['regions'])
                st.image(annotated_img,
                         caption=f"Bounding Box & {rch_regions} dải phân vùng chiều cao",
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
                - **Ranh giới {rch_regions} dải ngang:** {ranges_text}
                - **Vùng lấy LBP:** {fraction[0]}/{fraction[1]} phần dưới chai.
                """)

            st.markdown("##### 📊 Trực quan hóa 4 bộ đặc trưng của ảnh truy vấn:")
            fig = plot_feature_visualizations(q_feat, config)
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("---")
            st.subheader(f"2. Danh sách Top {len(results)} ảnh tương đồng nhất (Xếp thứ tự giảm dần)")

            cols = st.columns(len(results))
            for i, res in enumerate(results):
                with cols[i]:
                    img_path = PROJECT_DIR / res['filepath']

                    if os.path.exists(img_path):
                        img_match = Image.open(img_path)
                        st.image(img_match, use_container_width=True)
                    else:
                        st.error("Không tìm thấy ảnh")

                    badge_color = "#28a745" if res['similarity_percent'] >= 75 else "#ffc107" if res['similarity_percent'] >= 65 else "#6c757d"
                    st.markdown(f"""
                    <div style="text-align: center; border: 1px solid #ddd; border-radius: 8px; padding: 8px; background-color: #fdfdfd;">
                        <h4 style="margin: 0; color: #721c24;">Hạng #{i+1}</h4>
                        <span style="background-color: {badge_color}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 13px; font-weight: bold;">
                            {res['similarity_percent']}%
                        </span>
                        <p style="margin: 5px 0 0 0; font-size: 12px; font-weight: bold; color: #333;">{res['filename']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    with st.expander("Chi tiết điểm:", expanded=False):
                        st.write(f"- 🎨 Màu tổng thể (GCH): `{res['score_gch']:.3f}`")
                        st.write(f"- 🗺️ Màu {rch_regions} vùng (RCH): `{res['score_rch']:.3f}`")
                        st.write(f"- 📐 Dáng chai (TP): `{res['score_tp']:.3f}`")
                        st.write(f"- 🏷️ Kết cấu nhãn (LBP): `{res['score_lbp']:.3f}`")

    else:
        st.info("👈 Hãy chọn một ảnh mẫu hoặc tải ảnh lên để bắt đầu tìm kiếm.")


if __name__ == "__main__":
    main()

