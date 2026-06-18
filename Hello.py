from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

CS_KEYWORDS = [
    "computer",
    "software",
    "data",
    "network",
    "web",
    "information",
    "systems",
    "database",
    "cyber",
    "programmer",
    "developer",
    "analyst",
    "technologist",
    "support specialists",
    "quality assurance",
    "computer and information",
    "information systems",
]

LIKERT_MAP = {
    "Strongly disagree": 1,
    "Somewhat disagree": 2,
    "Neither agree nor disagree": 3,
    "Somewhat agree": 4,
    "Strongly agree": 5,
}

LLM_FAMILIARITY_MAP = {
    "No, I've never heard of them.": 1,
    "I have heard of them but don't know much about their functionalities.": 2,
    "I have some experience using them.": 3,
    "I use them regularly.": 4,
}

LLM_USE_MAP = {
    "No, I've never heard of them.": 1,
    "No, I have not used them for any work-related activities.": 2,
    "Yes, I have used them occasionally for specific tasks.": 3,
    "Yes, I use them every week in my work.": 4,
    "Yes, I use them every day in my work.": 5,
}


st.set_page_config(
    page_title="AI Agent trong Khoa học máy tính",
    layout="wide",
)


def is_cs_occupation(title: str) -> bool:
    title = (title or "").lower()
    return any(keyword in title for keyword in CS_KEYWORDS)


def infer_agent_pattern(task: str) -> str:
    text = (task or "").lower()
    if any(word in text for word in ["test", "quality", "qa"]):
        return "Điều phối kiểm thử và QA"
    if any(word in text for word in ["backup", "monitor", "install", "update", "maintain"]):
        return "Copilot vận hành và bảo trì"
    if any(word in text for word in ["document", "record", "report", "prepare", "compile"]):
        return "Tài liệu hóa và báo cáo"
    if any(word in text for word in ["analyze", "review", "evaluate", "inspect"]):
        return "Trợ lý phân tích"
    if any(word in text for word in ["communicat", "contact", "explain", "respond"]):
        return "Agent hỗ trợ giao tiếp"
    return "Tự động hóa quy trình"


def human_oversight_level(row: pd.Series) -> str:
    uncertainty = row.get("Involved Uncertainty", 0)
    agency = row.get("Human Agency Scale Rating", 0)
    communication = row.get("Interpersonal Communication Requirement", 0)
    if uncertainty >= 4 or agency >= 4 or communication >= 4:
        return "Cao"
    if uncertainty >= 3 or agency >= 3 or communication >= 3:
        return "Trung bình"
    return "Thấp"


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    desires = pd.read_csv(BASE_DIR / "domain_worker_desires.csv")
    worker = pd.read_csv(BASE_DIR / "domain_worker_metadata.csv")
    expert = pd.read_csv(BASE_DIR / "expert_rated_technological_capability.csv")
    task_meta = pd.read_csv(BASE_DIR / "task_statement_with_metadata.csv")
    return desires, worker, expert, task_meta


@st.cache_data(show_spinner=False)
def build_merged() -> pd.DataFrame:
    desires, _, expert, task_meta = load_data()

    desire_summary = (
        desires.groupby(["Task ID", "Occupation (O*NET-SOC Title)", "Task"], as_index=False)
        .agg(
            Automation_Desire=("Automation Desire Rating", "mean"),
            Human_Agency=("Human Agency Scale Rating", "mean"),
            Uncertainty=("Involved Uncertainty", "mean"),
            Interpersonal_Communication=("Interpersonal Communication Requirement", "mean"),
            Domain_Expertise=("Domain Expertise Requirement", "mean"),
            Physical_Action=("Physical Action Requirement", "mean"),
        )
        .rename(
            columns={
                "Automation_Desire": "Automation Desire Rating",
                "Human_Agency": "Human Agency Scale Rating",
                "Uncertainty": "Involved Uncertainty",
                "Interpersonal_Communication": "Interpersonal Communication Requirement",
                "Domain_Expertise": "Domain Expertise Requirement",
                "Physical_Action": "Physical Action Requirement",
            }
        )
    )

    expert_summary = (
        expert.groupby("Task ID", as_index=False)
        .agg(Automation_Capacity=("Automation Capacity Rating", "mean"))
        .rename(columns={"Automation_Capacity": "Automation Capacity Rating"})
    )

    merged = (
        desire_summary.merge(expert_summary, on="Task ID", how="inner")
        .merge(
            task_meta[
                [
                    "Task ID",
                    "Occupation (O*NET-SOC Title)",
                    "Task",
                    "Task Type",
                    "Category",
                    "Frequency",
                    "Importance",
                    "Relevance",
                    "Occupation Mean Annual Wage",
                    "Occupation Employment",
                    "Skill (O*NET Work Activity)",
                ]
            ],
            on=["Task ID", "Occupation (O*NET-SOC Title)", "Task"],
            how="left",
        )
    )

    merged["Automation Priority Score"] = (
        merged["Automation Desire Rating"] * merged["Automation Capacity Rating"]
    )
    merged["CS Relevance"] = merged["Occupation (O*NET-SOC Title)"].apply(is_cs_occupation)
    merged["Human Oversight"] = merged.apply(human_oversight_level, axis=1)
    merged["Recommended Pattern"] = merged["Task"].apply(infer_agent_pattern)

    return merged


def short_label(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}"


def make_simple_bar(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    x_title: str,
    y_title: str,
    hover_data: dict[str, object] | None = None,
) -> px.bar:
    fig = px.bar(
        df,
        x=x,
        y=y,
        orientation="h",
        color_discrete_sequence=["#2563eb"],
        hover_data=hover_data,
        title=title,
    )
    fig.update_layout(
        template="simple_white",
        showlegend=False,
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_title=x_title,
        yaxis_title=y_title,
        yaxis={"categoryorder": "total ascending"},
    )
    return fig


def apply_filters(
    df: pd.DataFrame,
    cs_only: bool,
    query: str,
) -> pd.DataFrame:
    filtered = df.copy()
    if cs_only:
        filtered = filtered[filtered["CS Relevance"]]
    if query:
        q = query.lower()
        mask = (
            filtered["Occupation (O*NET-SOC Title)"].str.lower().str.contains(q, na=False)
            | filtered["Task"].str.lower().str.contains(q, na=False)
            | filtered["Recommended Pattern"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]
    return filtered.sort_values("Automation Priority Score", ascending=False)


def render_project_docs() -> None:
    st.title("Tài liệu dự án")
    st.markdown(
        """
        Đây là phần tài liệu tóm tắt được nhúng trực tiếp vào `Hello.py`, để bạn có thể mở một
        file duy nhất mà vẫn xem được mô tả dự án, cách chạy và phần phân tích chính.
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Mô tả nhanh")
        st.markdown(
            """
            - Dự án phân tích dữ liệu từ người lao động, chuyên gia và mô tả nhiệm vụ.
            - Mục tiêu là tìm những công việc trong Khoa học máy tính nên ưu tiên ứng dụng AI Agent.
            - Mô hình tư duy chính: `worker -> task -> expert -> coordinator`.
            """
        )

        st.subheader("Cách chạy")
        st.code(
            """
pip install -r requirements.txt
streamlit run Hello.py
            """.strip(),
            language="bash",
        )

    with col2:
        st.subheader("Cấu trúc ứng dụng")
        st.markdown(
            """
            - `Tổng quan dữ liệu`: xem quy mô và thống kê 4 tập dữ liệu.
            - `Nhu cầu tự động hóa`: xem nơi người lao động muốn tự động hóa nhất.
            - `Năng lực công nghệ`: xem nơi công nghệ có khả năng triển khai tốt.
            - `Đề xuất AI Agent`: gợi ý nhiệm vụ và lộ trình triển khai.
            - `Phân tích nhiệm vụ`: bảng chi tiết cho từng task.
            - `Kết luận chiến lược`: chốt hướng đi ngắn gọn.
            """
        )

    st.markdown("---")
    st.subheader("Phân tích tóm tắt")
    st.markdown(
        """
        - Nhu cầu tự động hóa cao thường rơi vào các việc lặp lại, ghi chép, kiểm thử, giám sát và báo cáo.
        - Năng lực công nghệ tốt thường xuất hiện ở các nhiệm vụ có quy tắc rõ, dữ liệu ổn định và ít ngoại lệ.
        - AI Agent phù hợp nhất khi đóng vai copilot hoặc trợ lý quy trình, thay vì thay thế hoàn toàn con người.
        - Các nhiệm vụ có độ bất định cao, giao tiếp nhiều hoặc ảnh hưởng lớn đến người dùng nên giữ human-in-the-loop.
        """
    )

    st.info(
        "Nếu muốn, bạn có thể xóa các file README.md và analysis.md sau khi đã kiểm tra xong, vì nội dung chính đã nằm trong Hello.py."
    )


def main() -> None:
    desires, worker, expert, task_meta = load_data()
    merged = build_merged()

    st.sidebar.header("Điều hướng")
    page = st.sidebar.radio(
        "Chọn mục",
        [
            "Tổng quan dữ liệu",
            "Nhu cầu tự động hóa",
            "Năng lực công nghệ",
            "Đề xuất AI Agent",
            "Phân tích nhiệm vụ",
            "Kết luận chiến lược",
            "Tài liệu dự án",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.header("Bộ lọc")
    cs_only = st.sidebar.toggle("Chỉ nhóm liên quan Khoa học máy tính", value=True)
    query = st.sidebar.text_input("Từ khóa tìm kiếm")
    top_n = 6

    filtered = apply_filters(merged, cs_only, query)

    if filtered.empty:
        st.warning("Không có bản ghi nào khớp với bộ lọc hiện tại.")
        st.stop()

    if page == "Tổng quan dữ liệu":
        st.title("AI Agent trong Khoa học máy tính")
        st.markdown(
            """
            Ứng dụng này phân tích dữ liệu từ người lao động, nhiệm vụ và chuyên gia để tìm ra
            những công việc trong Khoa học máy tính nên ưu tiên ứng dụng AI Agent.
            """
        )

        overall = {
            "tasks": merged["Task ID"].nunique(),
            "occupations": merged["Occupation (O*NET-SOC Title)"].nunique(),
            "avg_desire": merged["Automation Desire Rating"].mean(),
            "avg_capacity": merged["Automation Capacity Rating"].mean(),
            "avg_priority": merged["Automation Priority Score"].mean(),
        }

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Số task", f"{overall['tasks']}")
        c2.metric("Số nghề nghiệp", f"{overall['occupations']}")
        c3.metric("Điểm mong muốn TB", short_label(overall["avg_desire"]))
        c4.metric("Điểm năng lực TB", short_label(overall["avg_capacity"]))
        c5.metric("Điểm ưu tiên TB", short_label(overall["avg_priority"]))

        st.caption(
            f"Số dòng đang xem: {len(filtered)} | Chỉ CS: {cs_only} | Từ khóa: {query or 'tất cả'}"
        )

        st.subheader("Tổng quan dữ liệu")
        summary = pd.DataFrame(
            [
                {
                    "Nguồn": "domain_worker_desires",
                    "Dòng": len(desires),
                    "Nghề nghiệp": desires["Occupation (O*NET-SOC Title)"].nunique(),
                    "Task": desires["Task ID"].nunique(),
                },
                {
                    "Nguồn": "domain_worker_metadata",
                    "Dòng": len(worker),
                    "Nghề nghiệp": worker["Occupation (O*NET-SOC Title)"].nunique(),
                    "Task": "Không áp dụng",
                },
                {
                    "Nguồn": "expert_rated_technological_capability",
                    "Dòng": len(expert),
                    "Nghề nghiệp": expert["Occupation (O*NET-SOC Title)"].nunique(),
                    "Task": expert["Task ID"].nunique(),
                },
                {
                    "Nguồn": "task_statement_with_metadata",
                    "Dòng": len(task_meta),
                    "Nghề nghiệp": task_meta["Occupation (O*NET-SOC Title)"].nunique(),
                    "Task": task_meta["Task ID"].nunique(),
                },
            ]
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)

    elif page == "Nhu cầu tự động hóa":
        st.subheader("Phân tích nhu cầu tự động hóa của người lao động")
        desire_by_occupation = (
            filtered.groupby("Occupation (O*NET-SOC Title)", as_index=False)
            .agg(
                Điểm_mong_muốn_TB=("Automation Desire Rating", "mean"),
                Số_task=("Task ID", "nunique"),
            )
            .sort_values("Điểm_mong_muốn_TB", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            make_simple_bar(
                desire_by_occupation,
                x="Điểm_mong_muốn_TB",
                y="Occupation (O*NET-SOC Title)",
                title="Top nghề nghiệp có nhu cầu tự động hóa cao",
                x_title="Điểm mong muốn",
                y_title="Nghề nghiệp",
                hover_data={"Số_task": True, "Điểm_mong_muốn_TB": ":.2f"},
            ),
            use_container_width=True,
        )
        st.write(
            "Kết luận nhanh: các công việc lặp lại, ghi chép nhiều và ít phụ thuộc tương tác người thường có nhu cầu tự động hóa cao hơn."
        )

    elif page == "Năng lực công nghệ":
        st.subheader("Phân tích năng lực công nghệ")
        capacity_by_occupation = (
            filtered.groupby("Occupation (O*NET-SOC Title)", as_index=False)
            .agg(
                Điểm_năng_lực_TB=("Automation Capacity Rating", "mean"),
                Số_task=("Task ID", "nunique"),
            )
            .sort_values("Điểm_năng_lực_TB", ascending=False)
            .head(top_n)
        )
        st.plotly_chart(
            make_simple_bar(
                capacity_by_occupation,
                x="Điểm_năng_lực_TB",
                y="Occupation (O*NET-SOC Title)",
                title="Top nghề nghiệp có năng lực công nghệ cao",
                x_title="Điểm năng lực",
                y_title="Nghề nghiệp",
                hover_data={"Số_task": True, "Điểm_năng_lực_TB": ":.2f"},
            ),
            use_container_width=True,
        )
        st.write(
            "Kết luận nhanh: nhiệm vụ có quy tắc rõ, dữ liệu ổn định và ít ngoại lệ thường là nơi AI có năng lực triển khai tốt hơn."
        )

    elif page == "Đề xuất AI Agent":
        st.subheader("Đề xuất AI Agent và lộ trình triển khai")
        best_task = filtered.iloc[0]
        st.markdown(
            f"""
**Nhiệm vụ ưu tiên:** {best_task['Task']}

- Nghề nghiệp: {best_task['Occupation (O*NET-SOC Title)']}
- Điểm ưu tiên: {best_task['Automation Priority Score']:.2f}
- Mẫu AI Agent gợi ý: {best_task['Recommended Pattern']}
- Mức giám sát: {best_task['Human Oversight']}
"""
        )
        st.markdown("**Lộ trình triển khai ngắn gọn**")
        st.markdown(
            """
            - Bước 1: chọn các task lặp lại, quy tắc rõ và có điểm ưu tiên cao.
            - Bước 2: triển khai AI Agent ở vai trò copilot hoặc trợ lý quy trình.
            - Bước 3: giữ con người duyệt ở các bước có độ bất định cao.
            - Bước 4: đo chất lượng, log kết quả và mở rộng dần theo phản hồi thực tế.
            """
        )
        st.markdown("**Một vài gợi ý nổi bật**")
        for _, row in filtered.head(min(3, top_n)).iterrows():
            st.markdown(f"- **{row['Occupation (O*NET-SOC Title)']}**: {row['Task']}")

    elif page == "Phân tích nhiệm vụ":
        st.subheader("Phân tích nhiệm vụ chi tiết")
        detail_df = filtered[
            [
                "Occupation (O*NET-SOC Title)",
                "Task",
                "Automation Desire Rating",
                "Automation Capacity Rating",
                "Automation Priority Score",
                "Human Oversight",
                "Recommended Pattern",
            ]
        ].head(25)
        st.dataframe(detail_df, use_container_width=True, height=430)
        csv_bytes = detail_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Tải xuống CSV",
            data=csv_bytes,
            file_name="ai_agent_task_detail.csv",
            mime="text/csv",
        )

    elif page == "Kết luận chiến lược":
        st.subheader("Kết luận chiến lược")
        st.markdown(
            """
            - AI Agent nên được ưu tiên cho các nhiệm vụ lặp lại, có thể đo lường và có quy tắc rõ.
            - Các nhiệm vụ có độ bất định cao, liên quan giao tiếp nhiều hoặc ảnh hưởng lớn đến con người cần giữ human-in-the-loop.
            - Cách triển khai tốt nhất là bắt đầu từ copilot, sau đó mới nâng dần mức tự động hóa.
            - Với bộ dữ liệu này, hướng đi hợp lý là tập trung vào QA, vận hành, báo cáo, tài liệu hóa và giám sát.
            """
        )
        st.info(
            "Giá trị chính của AI Agent là giảm tải cho các bước lặp lại, không phải thay thế hoàn toàn vai trò con người."
        )

    elif page == "Tài liệu dự án":
        render_project_docs()


if __name__ == "__main__":
    main()
