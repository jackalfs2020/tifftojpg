import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import zipfile
import os
import tempfile

# 允许处理超大尺寸的 TIFF 图片
Image.MAX_IMAGE_PIXELS = None


def transfer_color(style_img, content_img):
    """
    经典的 Reinhard 色彩迁移算法 (LAB 空间特征映射)
    """
    # 统一转为 RGB NumPy 数组
    style_rgb = np.array(style_img.convert('RGB'))
    content_rgb = np.array(content_img.convert('RGB'))

    # 转到 LAB 色彩空间（OpenCV 中 uint8 类型的 LAB 取值为 0-255，随后转为 float32 方便计算）
    style_lab = cv2.cvtColor(style_rgb, cv2.COLOR_RGB2LAB).astype("float32")
    content_lab = cv2.cvtColor(content_rgb, cv2.COLOR_RGB2LAB).astype("float32")

    # 计算均值和标准差
    s_mean, s_std = cv2.meanStdDev(style_lab)
    c_mean, c_std = cv2.meanStdDev(content_lab)

    s_mean, s_std = s_mean.flatten(), s_std.flatten()
    c_mean, c_std = c_mean.flatten(), c_std.flatten()

    # 防止纯色图片标准差为 0 导致除以零崩溃
    c_std = np.where(c_std == 0, 1e-5, c_std)

    # 映射核心公式： (目标通道 - 目标均值) * (参考标准差 / 目标标准差) + 参考均值
    result_lab = np.empty_like(content_lab)
    for i in range(3):
        result_lab[:, :, i] = (content_lab[:, :, i] - c_mean[i]) * (s_std[i] / c_std[i]) + s_mean[i]

    # 限制数值在合法范围内，并转换回 uint8 图像格式
    result_lab = np.clip(result_lab, 0, 255).astype("uint8")
    result_rgb = cv2.cvtColor(result_lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(result_rgb)


# ===== 网页 UI 构建 =====
st.set_page_config(page_title="TIFF 批量转 JPG & 色彩迁移", page_icon="🎨", layout="centered")

st.title("🎨 批量 TIFF 转 JPG 兼 色彩迁移")
st.markdown("上传一张**示例风格图片**，系统会提取它的色调并批量套用到你的 **TIFF** 图片上，最后转化为 **JPG** 打包下载。")

st.subheader("1. 提取色彩风格 (可选)")
st.info("💡 如果不上传示例图，则仅作格式转换（TIFF -> JPG）。")
style_file = st.file_uploader("选择示例色彩风格图 (JPG/PNG)", type=['jpg', 'jpeg', 'png'])

style_img = None
if style_file:
    style_img = Image.open(style_file)
    st.image(style_img, caption="已成功提取色彩风格", width=300)

st.subheader("2. 批量上传待处理的 TIFF 图片")
st.warning("⚠️ 注意：如果部署在 Zeabur 免费版，请不要一次性上传上百张分辨率极高的巨型 TIFF，以免内存溢出(OOM)。")
tiff_files = st.file_uploader("选择需要处理的 TIFF 文件", type=['tiff', 'tif'], accept_multiple_files=True)

if tiff_files:
    if st.button("🚀 开始批量转换与处理", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # 使用临时文件夹存放生成的 ZIP，防止占用过多运行内存
        temp_dir = tempfile.mkdtemp()
        zip_path = os.path.join(temp_dir, "processed_images.zip")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for i, file in enumerate(tiff_files):
                status_text.text(f"正在处理: {file.name} ({i+1}/{len(tiff_files)})...")
                try:
                    content_img = Image.open(file)

                    if style_img:
                        processed_img = transfer_color(style_img, content_img)
                    else:
                        processed_img = content_img.convert("RGB")

                    # 转为 JPG 并存入流
                    img_buffer = io.BytesIO()
                    processed_img.save(img_buffer, format="JPEG", quality=95)

                    # 写入 ZIP，修改后缀为 .jpg
                    base_name = os.path.splitext(file.name)[0]
                    zip_file.writestr(f"{base_name}.jpg", img_buffer.getvalue())

                except Exception as e:
                    st.error(f"处理 {file.name} 时出错: {str(e)}")

                progress_bar.progress((i + 1) / len(tiff_files))

        status_text.success("✅ 全部处理完成！请点击下方按钮下载。")

        # 将 ZIP 文件路径存入 Session State 防止页面刷新状态丢失
        st.session_state['zip_path'] = zip_path

# 提供下载按钮
if 'zip_path' in st.session_state and os.path.exists(st.session_state['zip_path']):
    with open(st.session_state['zip_path'], "rb") as fp:
        st.download_button(
            label="📦 立即下载处理好的 ZIP 压缩包",
            data=fp,
            file_name="processed_images.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True
        )


