# -*- coding: utf-8 -*-
"""
TongueFusion — Streamlit Web UI

支持图片上传和摄像头拍照两种模式。
调用后端 API 获取分类 + 检测 + 诊断结果。

用法:
    streamlit run web/app_fusion.py
"""
import base64
import os
import requests
import streamlit as st

st.set_page_config(
    page_title="舌诊系统",
    page_icon="👅",
    layout="wide",
)

API_ORIGIN = os.environ.get("TONGUE_API_ORIGIN", "http://127.0.0.1:8000").rstrip("/")
API_URL = API_ORIGIN + "/api/v1/tongue/analyze"


def call_api(image_bytes, content_type, member_id, token="", generate_gradcam=False):
    files = {"file": ("tongue.jpg", image_bytes, content_type)}
    data = {"member_id": str(member_id), "generate_gradcam": str(generate_gradcam).lower()}
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    resp = requests.post(API_URL, files=files, data=data, headers=headers, timeout=150)
    resp.raise_for_status()
    return resp.json()


def display_base64_image(b64_str, caption=""):
    if b64_str:
        img_data = base64.b64decode(b64_str)
        st.image(img_data, caption=caption, use_container_width=True)


def display_result_image(data, kind, caption, token):
    """Fetch protected image URLs on the server; keep compatibility with old responses."""
    url = data.get(f"{kind}_image_url") or ""
    if url.startswith("/uploads/"):
        response = requests.get(
            API_ORIGIN + url,
            headers={"Authorization": f"Bearer {token}"}, timeout=30,
        )
        response.raise_for_status()
        st.image(response.content, caption=caption, use_container_width=True)
        return True
    b64 = data.get(f"{kind}_image")
    if b64:
        display_base64_image(b64, caption)
        return True
    return False


def select_account_member():
    token = st.session_state.get("tongue_token", "")
    if not token:
        with st.sidebar.form("login"):
            st.subheader("登录")
            username = st.text_input("用户名", autocomplete="username")
            password = st.text_input("密码", type="password")
            submitted = st.form_submit_button("登录")
        if submitted:
            try:
                response = requests.post(
                    API_ORIGIN + "/api/v1/auth/login",
                    json={"username": username.strip(), "password": password}, timeout=15,
                )
                result = response.json()
                if not response.ok or not (result.get("data") or {}).get("token"):
                    st.sidebar.error(result.get("detail") or result.get("message") or "登录失败")
                else:
                    st.session_state["tongue_token"] = result["data"]["token"]
                    st.rerun()
            except requests.RequestException:
                st.sidebar.error("无法连接服务，请稍后重试")
        return "", None
    if st.sidebar.button("退出登录"):
        st.session_state.pop("tongue_token", None)
        st.session_state.pop("member_id", None)
        st.rerun()
    try:
        response = requests.get(
            API_ORIGIN + "/api/v1/members",
            headers={"Authorization": f"Bearer {token}"}, timeout=15,
        )
        if response.status_code == 401:
            st.session_state.pop("tongue_token", None)
            st.session_state.pop("member_id", None)
            st.rerun()
        response.raise_for_status()
        members = response.json().get("data") or []
    except requests.RequestException:
        st.sidebar.error("家庭成员加载失败，请重试")
        return token, None
    if not members:
        st.sidebar.info("请先在家庭管理页面添加成员")
        st.sidebar.link_button("管理家庭成员", API_ORIGIN + "/family")
        return token, None
    names = {m["id"]: m["name"] for m in members}
    if st.session_state.get("member_id") not in names:
        st.session_state.pop("member_id", None)
    selected = st.sidebar.selectbox(
        "家庭成员", list(names), format_func=names.get, key="member_id",
        index=None, placeholder="请选择成员",
    )
    return token, selected


def main():
    st.title("双分支舌诊系统")
    st.markdown("YOLO 检测 + 多任务分类 融合诊断")

    token, member_id = select_account_member()
    if not token:
        st.info("请先登录")
        return

    tab_upload, tab_camera = st.tabs(["上传图片", "摄像头拍照"])

    image_bytes = None
    content_type = "image/jpeg"

    with tab_upload:
        uploaded = st.file_uploader(
            "选择舌照图片",
            type=["jpg", "jpeg", "png"],
            key="uploader",
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            content_type = uploaded.type or "image/jpeg"
            st.image(image_bytes, caption="已上传图片", use_container_width=True)

    with tab_camera:
        st.caption("点击下方按钮拍照（一次性拍照，不支持自动连拍）")
        photo = st.camera_input("点击拍照")
        if photo is not None:
            image_bytes = photo.getvalue()
            content_type = "image/jpeg"
            st.image(image_bytes, caption="已拍照", use_container_width=True)

    generate_gradcam = st.checkbox("生成解释热力图（分析时间会稍长）", value=False)

    if image_bytes and st.button("开始分析", type="primary"):
        if member_id is None:
            st.warning("请先选择家庭成员")
            return
        with st.spinner("正在分析..."):
            try:
                result = call_api(image_bytes, content_type, member_id, token, generate_gradcam)
            except requests.exceptions.ConnectionError:
                st.error(f"无法连接服务器，请确认后端已启动 ({API_ORIGIN})")
                return
            except Exception as e:
                st.error(f"请求失败: {e}")
                return

        if result.get("code") != 0:
            st.error(result.get("message", "分析失败"))
            return

        data = result.get("data", {})

        st.divider()
        st.header("分析结果")

        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("舌体分割")
            try:
                display_result_image(data, "segmented", "分割裁剪", token)
            except requests.RequestException:
                st.warning("分割图片加载失败，请重试")

            st.subheader("解释热力图")
            try:
                if not display_result_image(data, "gradcam", "模型关注区域", token):
                    st.caption("本次未生成解释热力图，下次分析前可勾选生成。")
            except requests.RequestException:
                st.warning("热力图加载失败，请重试")

        with col_right:
            st.subheader("检测结果")
            detection = data.get("detection", {})
            if detection.get("enabled"):
                try:
                    display_result_image(data, "detection", "病灶定位", token)
                except requests.RequestException:
                    st.warning("检测图片加载失败，请重试")

                summary = detection.get("summary", {})
                if summary:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("检出数量", summary.get("total_count", 0))
                    m2.metric("病灶面积占比", f"{summary.get('lesion_area_ratio', 0):.1%}")
                    class_counts = summary.get("class_counts", {})
                    m3.metric("异常类型数", len(class_counts))

                    if class_counts:
                        st.write("各类检出:")
                        for name, count in class_counts.items():
                            st.write(f"- {name}: {count} 处")
            else:
                st.info("检测模型未加载（占位模式）。训练完成后将显示病灶定位结果。")

            boxes = detection.get("boxes", [])
            if boxes:
                with st.expander(f"检测详情 ({len(boxes)} 项)"):
                    for i, box in enumerate(boxes, 1):
                        st.write(
                            f"{i}. {box['class_name']} — "
                            f"置信度 {box['confidence']:.0%}, "
                            f"面积 {box['area']:.0f}px²"
                        )

        st.divider()
        st.header("分类诊断")

        col1, col2, col3, col4 = st.columns(4)

        for col, task_key, task_label in [
            (col1, "color", "舌色"),
            (col2, "coated", "苔色"),
            (col3, "crack", "裂纹"),
            (col4, "indent", "齿痕"),
        ]:
            task_data = data.get(task_key, {})
            col.metric(task_label, task_data.get("name", "-"))
            conf = task_data.get("confidence", 0)
            col.progress(conf, text=f"置信度 {conf:.0%}")

        st.divider()
        st.header("诊断建议")

        suggestion = data.get("suggestion", "")
        if suggestion:
            st.info(suggestion)

        warnings = data.get("warnings", [])
        if warnings:
            for w in warnings:
                st.warning(w)

        if data.get("rejected"):
            st.error("诊断被拒绝：置信度过低，请重新拍摄清晰的舌照。")

        health_report = data.get("health_report", {})
        if health_report:
            with st.expander("详细健康报告"):
                st.json(health_report)


if __name__ == "__main__":
    main()
