import os
import streamlit as st
from workflow import StudyPackWorkflow, WorkflowContext


st.set_page_config(
    page_title="AI Study-Pack Workflow Studio",
    page_icon="🎓",
    layout="wide",
)


def format_pack_as_markdown(ctx: WorkflowContext) -> str:
    """Converts the final refined study pack into a downloadable Markdown file."""
    pack = ctx.final_pack
    if not pack:
        return ""

    lines = [
        f"# {pack.title}",
        f"**Target Level:** {ctx.level} | **Goal:** {ctx.goal}\n",
        "## Executive Summary",
        f"{pack.executive_summary}\n",
        "---",
    ]

    for idx, sec in enumerate(pack.refined_sections, 1):
        lines.extend([
            f"## Module {idx}: {sec.module_title}",
            f"### Core Explanation\n{sec.core_explanation}\n",
            f"### Real-World Analogy\n> {sec.real_world_analogy}\n",
            f"### Worked Example\n{sec.worked_example}\n",
            "### Key Takeaways",
            *[f"- {pt}" for pt in sec.key_takeaways],
            "\n---",
        ])

    lines.append("## Self-Assessment Quiz\n")
    for idx, q in enumerate(pack.final_assessment.questions, 1):
        lines.append(f"**Q{idx}. {q.question}**")
        for opt in q.options:
            lines.append(f"- {opt}")
        lines.append(f"\n*Correct Answer:* **{q.correct_answer}** — {q.explanation}\n")

    lines.extend([
        "## Hands-On Practical Exercise",
        f"{pack.final_assessment.practical_exercise}\n",
        "## Study Tips",
        *[f"- {tip}" for tip in pack.study_tips],
    ])
    return "\n".join(lines)


# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Workflow Configuration")
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Required to execute the 5-stage Gemini workflow.",
    )
    model_id = st.selectbox(
        "Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )
    max_retries = st.slider("Stage Retry Limit", min_value=0, max_value=3, value=2)

    st.divider()
    st.markdown(
        "**Pipeline Stages:**\n"
        "1. 🗺️ **Planning** (Curriculum & Objectives)\n"
        "2. ✍️ **Content Generation** (Lessons & Examples)\n"
        "3. 📝 **Assessment** (MCQs & Exercise)\n"
        "4. 🔍 **Review** (Quality Audit & Scoring)\n"
        "5. ✨ **Refinement** (Final Polish)"
    )

# --- Main UI ---
st.title("🎓 Multi-Stage AI Study-Pack Generator")
st.caption("Decomposed 5-stage agentic workflow with context passing, quality review, and error recovery.")

with st.form("study_request_form"):
    col1, col2 = st.columns([2, 1])
    with col1:
        topic = st.text_input(
            "Study Topic",
            placeholder="e.g., Retrieval-Augmented Generation (RAG) with Vector Databases",
        )
    with col2:
        level = st.selectbox(
            "Proficiency Level",
            ["Beginner", "Intermediate", "Advanced"],
            index=1,
        )

    goal = st.text_input(
        "Specific Learning Goal",
        placeholder="e.g., Understand core architecture and build a working prototype in Python",
    )
    submitted = st.form_submit_button("🚀 Run 5-Stage AI Workflow", use_container_width=True)

if "workflow_ctx" not in st.session_state:
    st.session_state.workflow_ctx = None

if submitted:
    if not api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    elif not topic.strip() or not goal.strip():
        st.warning("Please provide both a Study Topic and a Learning Goal.")
    else:
        workflow = StudyPackWorkflow(api_key=api_key, model_id=model_id, max_retries=max_retries)

        with st.status("Executing Multi-Stage AI Workflow...", expanded=True) as status_box:
            progress_bar = st.progress(0)
            stage_placeholder = st.empty()

            def handle_progress(step: int, message: str, current_ctx: WorkflowContext):
                progress_bar.progress((step - 1) / 5)
                stage_placeholder.write(f"⏳ {message}")

            result_ctx = workflow.run(
                topic=topic.strip(),
                level=level,
                goal=goal.strip(),
                on_stage_update=handle_progress,
            )
            st.session_state.workflow_ctx = result_ctx

            if result_ctx.errors:
                status_box.update(label="Workflow Halted Due to Stage Error", state="error", expanded=True)
            else:
                progress_bar.progress(1.0)
                stage_placeholder.write("✅ All 5 stages completed successfully!")
                status_box.update(label="Study Pack Generated & Verified!", state="complete", expanded=False)

# --- Render Results ---
ctx: WorkflowContext = st.session_state.workflow_ctx

if ctx:
    if ctx.errors:
        for stage_name, err in ctx.errors.items():
            st.error(f"**Error in {stage_name} Stage:** {err}")
        with st.expander("View Execution Logs & Partial Context"):
            st.json(ctx.model_dump())

    if ctx.final_pack:
        pack = ctx.final_pack

        # Top Metrics & Download
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Modules", len(pack.refined_sections))
        m2.metric("Quiz Questions", len(pack.final_assessment.questions))
        m3.metric("Reviewer Score", f"{ctx.review.quality_score}/10" if ctx.review else "N/A")
        with m4:
            st.download_button(
                label="📥 Download Markdown",
                data=format_pack_as_markdown(ctx),
                file_name=f"{ctx.topic.lower().replace(' ', '_')}_study_pack.md",
                mime="text/markdown",
                use_container_width=True,
            )

        tab_pack, tab_quiz, tab_pipeline = st.tabs([
            "📚 Final Study Pack",
            "🧠 Interactive Assessment",
            "🔬 Workflow Context & Audit Inspector",
        ])

        # Tab 1: Final Refined Study Pack
        with tab_pack:
            st.header(pack.title)
            st.info(pack.executive_summary)

            for idx, section in enumerate(pack.refined_sections, 1):
                with st.expander(f"Module {idx}: {section.module_title}", expanded=(idx == 1)):
                    st.markdown("#### Core Explanation")
                    st.write(section.core_explanation)

                    st.markdown("#### Real-World Analogy")
                    st.info(section.real_world_analogy)

                    st.markdown("#### Worked Example")
                    st.markdown(section.worked_example)

                    st.markdown("#### Key Takeaways")
                    for takeaway in section.key_takeaways:
                        st.markdown(f"- {takeaway}")

            st.subheader("💡 Recommended Study Tips")
            for tip in pack.study_tips:
                st.markdown(f"- {tip}")

        # Tab 2: Interactive Quiz
        with tab_quiz:
            st.subheader("Knowledge Check")
            for idx, q in enumerate(pack.final_assessment.questions, 1):
                st.markdown(f"**Q{idx}. {q.question}**")
                user_choice = st.radio(
                    f"Select an answer for Q{idx}:",
                    options=q.options,
                    key=f"quiz_q_{idx}",
                    index=None,
                )
                if user_choice:
                    if user_choice == q.correct_answer:
                        st.success(f"Correct! {q.explanation}")
                    else:
                        st.error(f"Incorrect. Correct answer: **{q.correct_answer}**. {q.explanation}")
                st.divider()

            st.subheader("🛠️ Hands-On Practical Exercise")
            st.warning(pack.final_assessment.practical_exercise)

        # Tab 3: Inspect Context Passing Across Stages
        with tab_pipeline:
            st.subheader("Stage Execution Logs")
            for log in ctx.logs:
                st.text(log)

            st.divider()
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Stage 1: Curriculum Plan")
                if ctx.plan:
                    st.json(ctx.plan.model_dump())
            with col_b:
                st.subheader("Stage 4: Quality Review Audit")
                if ctx.review:
                    st.json(ctx.review.model_dump())
