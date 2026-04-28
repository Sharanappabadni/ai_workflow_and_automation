"""
Content Generation Pipeline Framework — Streamlit UI

Covers:
  - Step Tester: run a single step in isolation (User Story 3)
  - Batch Runner: run all rows with live progress + per-step status (User Story 5)
  - Checkpoint Viewer: inspect and resume interrupted runs (User Story 5)

Run with:
  streamlit run streamlit_app.py
"""

from __future__ import annotations

import io
import json
import sys
import traceback
from pathlib import Path

import streamlit as st
import yaml

# ── project root on path so pipeline_framework is importable ─────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from pipeline_framework import PipelineConfig, PipelineEngine, RowResult
from pipeline_framework.config import StepConfig, LoopStepConfig
from pipeline_framework.checkpoint import CheckpointManager

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pipeline Framework",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Mock invoker (demo mode — no API keys required)
# ─────────────────────────────────────────────────────────────────────────────

def _demo_invoke(model_config: dict, prompt: str, **kwargs) -> str:
    """Return realistic-looking stub responses keyed on prompt content."""
    pid = model_config.get("model_id", "")
    max_tok = kwargs.get("max_tokens", 4096)

    if "ANALYSIS FROM PREVIOUS STEP" in prompt or "generate 29" in prompt.lower():
        return _mock_ailit_json()

    if "read-aloud passage" in prompt.lower() or "practice passage" in prompt.lower():
        return (
            "###Reading Comprehension Practice Passage\n"
            "**Grade**: PreK\n**Lexile**: 80L\n**Word Count**: 72\n"
            "**Title**: The Busy Bee\n\n"
            "Zuri watched a tiny bee fly from flower to flower.\n"
            "The bee was very busy. It moved quickly through the garden.\n"
            "Zuri stood very still so she would not scare it.\n"
            "The bee gathered nectar from each bright bloom.\n"
            "When the bee flew away, Zuri smiled.\n"
            "She was glad she had watched so carefully.\n\n"
            "[image description: a child standing still near flowers while a bee hovers nearby]"
        )

    if "vocabulary" in prompt.lower() and "extract" in prompt.lower():
        return (
            "###Vocabulary Words\n"
            "[gathered: collected things from different places and brought them together]\n"
            "[carefully: doing something slowly and paying close attention]"
        )

    if "standards analysis" in prompt.lower() or "content analysis" in prompt.lower():
        return (
            "### Standards Analysis\n"
            "The standard requires students to identify how bias in training data "
            "affects model behavior. Key verbs: identify, explain, evaluate.\n\n"
            "### Objective Analysis\n"
            "Objectives align to foundational AI literacy concepts at DOK 2.\n\n"
            "### Reconciliation\n"
            "Both standards and objectives emphasize critical evaluation of AI systems.\n\n"
            "### Instructional Context\n"
            "- Key vocabulary for items: algorithm, bias, training data\n"
            "- Key topics: model fairness, data quality\n"
            "- Examples to avoid: specific vendor product names\n"
            "- Potential misconceptions: AI as sentient or always correct\n\n"
            "### Mastery Definition\n"
            "Students demonstrate mastery when they can explain, using specific "
            "examples, how biased training data leads to biased model outputs and "
            "describe one strategy for reducing bias in AI systems."
        )

    # Generic fallback
    return (
        f"[Demo response — step used {max_tok} max tokens]\n"
        f"Prompt length: {len(prompt)} characters.\n"
        f"Model: {pid}"
    )


def _mock_ailit_json() -> str:
    scopes = ["test"] * 4 + ["practiceassessment"] * 3 + ["exam"] * 2 + ["quiz"] * 20
    items = []
    stems = [
        "What best describes algorithmic bias?",
        "How does training data affect model outputs?",
        "Which scenario demonstrates an AI fairness concern?",
        "What is the primary purpose of a validation dataset?",
    ]
    for i, scope in enumerate(scopes):
        stem = stems[i % len(stems)]
        items.append({
            "type": "questionitem",
            "createEmptyQuestionIfMissing": False,
            "components": [{
                "type": "question",
                "questionjson": {
                    "type": "mcq",
                    "stimulus": f"<p>{stem}</p>",
                    "options": [
                        {"label": "Systematic errors from biased training data", "value": "0"},
                        {"label": "Random hardware failures", "value": "1"},
                        {"label": "A syntax error in code", "value": "2"},
                        {"label": "Slow internet connection", "value": "3"},
                    ],
                    "shuffle_options": True,
                    "multiple_responses": False,
                    "is_math": False,
                    "feedback_attempts": 0,
                    "validation": {
                        "scoring_type": "exactMatch",
                        "valid_response": {"score": 1, "value": ["0"]},
                    },
                },
                "feedback": None, "help": None,
            }],
            "answerexplanation": "Rationale: Algorithmic bias originates from patterns in training data.",
            "metadata": [
                {"key": "meta:DOK", "value": ["2"]},
                {"key": "meta:Scope", "value": [scope]},
                {"key": "src:ObjectiveID", "value": [str((i % 3) + 1)]},
            ],
        })
    return json.dumps({
        "mastery_definition": "Students can identify and explain algorithmic bias with real-world examples.",
        "questionitems": items,
    }, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

PIPELINE_DIR = ROOT / "pipeline_configs"

SAMPLE_DATA = {
    "AI Literacy Assessment": [
        {
            "lesson_code": "AIL-101",
            "about": "Introduction to machine learning and how models learn from data.",
            "LQ": "How does training data shape what an AI model learns?",
            "LOs": "1. Define algorithmic bias.\n2. Explain training data influence.\n3. Evaluate fairness.",
            "vocab": "algorithm, bias, training data, model, accuracy",
            "standards": "CSTA 3A-AP-16",
            "manuscript": "Lesson 1: AI models learn from data. Biased data creates biased models.",
        },
        {
            "lesson_code": "AIL-102",
            "about": "Neural networks and how they process information through layers.",
            "LQ": "What happens inside a neural network when it processes an image?",
            "LOs": "1. Describe neural network structure.\n2. Explain weight adjustment.\n3. Identify applications.",
            "vocab": "neuron, weight, layer, activation function",
            "standards": "CSTA 3B-AP-08",
            "manuscript": "Lesson 2: Neural networks consist of layers. Weights adjust via backpropagation.",
        },
    ],
    "PreK Reading Comprehension and Vocabulary": [
        {
            "lesson_number": "L01",
            "lesson_type": "RCV",
            "comp_objectives": "Identify the main character and describe a key event.",
            "vocab_objective": "Understand words that describe movement and action.",
            "lesson_theme": "Nature",
            "lesson_topic": "Bees and gardens",
        },
        {
            "lesson_number": "L02",
            "lesson_type": "RCV",
            "comp_objectives": "Identify the setting and explain how a character feels.",
            "vocab_objective": "Understand words that describe emotions.",
            "lesson_theme": "Community",
            "lesson_topic": "Helpers in our neighborhood",
        },
    ],
}


@st.cache_data
def load_pipeline_names() -> list[str]:
    return sorted(
        p.stem.replace("_", " ").title()
        for p in PIPELINE_DIR.glob("*.yaml")
    )


@st.cache_data
def load_pipeline_config(yaml_path: str) -> dict:
    return yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))


def get_yaml_path(display_name: str) -> Path:
    slug = display_name.lower().replace(" ", "_")
    matches = list(PIPELINE_DIR.glob(f"*{slug.split('_')[0]}*.yaml"))
    # More precise match
    for p in PIPELINE_DIR.glob("*.yaml"):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        if raw.get("name", "").lower() == display_name.lower():
            return p
    return matches[0] if matches else list(PIPELINE_DIR.glob("*.yaml"))[0]


def build_engine(config: PipelineConfig, use_demo: bool) -> PipelineEngine:
    invoker = _demo_invoke if use_demo else None
    return PipelineEngine(
        config,
        model_invoker_fn=invoker,
        continue_on_error=True,
    )


def flat_steps(config: PipelineConfig) -> list[StepConfig]:
    return config._flat_steps()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> tuple[PipelineConfig | None, bool]:
    st.sidebar.title("Pipeline Framework")
    st.sidebar.markdown("---")

    pipeline_names = load_pipeline_names()
    if not pipeline_names:
        st.sidebar.error("No pipeline YAML files found in pipeline_configs/")
        return None, True

    selected_name = st.sidebar.selectbox("Select Pipeline", pipeline_names)
    yaml_path = get_yaml_path(selected_name)

    use_demo = st.sidebar.toggle("Demo Mode (no API keys)", value=True)
    if use_demo:
        st.sidebar.success("Using mock model responses")
    else:
        st.sidebar.warning("Real mode: requires API credentials in environment")

    # Load config (disable file-existence checks for demo)
    try:
        raw = load_pipeline_config(str(yaml_path))
        # In demo mode, skip schema file validation
        if use_demo:
            for step in raw.get("steps", []):
                step["validate_output"] = False
        config = PipelineConfig.from_dict(raw)
    except Exception as e:
        st.sidebar.error(f"Config error: {e}")
        return None, use_demo

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{config.name}**")
    st.sidebar.markdown(f"Version: `{config.version}`")
    if config.description:
        st.sidebar.caption(config.description)
    st.sidebar.markdown(f"**Steps:** {len(config.steps)}")
    for step in config.ordered_steps():
        if isinstance(step, LoopStepConfig):
            st.sidebar.markdown(f"  - `{step.id}` *(loop)*")
        else:
            st.sidebar.markdown(f"  - `{step.id}`")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Provider:** `{config.model.provider}` · `{config.model.model_id}`"
    )

    return config, use_demo


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Step Tester
# ─────────────────────────────────────────────────────────────────────────────

def render_step_tester(config: PipelineConfig, use_demo: bool):
    st.header("Step Tester")
    st.caption(
        "Run a single pipeline step in isolation. "
        "Perfect for iterating on prompts without running the full chain."
    )

    steps = [s for s in config.ordered_steps() if isinstance(s, StepConfig)]
    if not steps:
        st.info("No runnable steps found.")
        return

    step_labels = {s.id: f"[{s.order}] {s.name}" for s in steps}
    selected_id = st.selectbox(
        "Select Step",
        options=list(step_labels.keys()),
        format_func=lambda x: step_labels[x],
    )
    selected_step = next(s for s in steps if s.id == selected_id)

    st.markdown(f"**Max tokens:** `{selected_step.max_tokens}`")
    if selected_step.validate_output:
        st.markdown(f"**Output validation:** enabled (schema: `{selected_step.validation.schema_path}`)")

    st.markdown("---")
    st.subheader("Context Inputs")
    st.caption(
        "Fill in the values that would normally come from a CSV row "
        "or prior step outputs."
    )

    # Determine which placeholders this step needs
    from pipeline_framework.placeholder import extract_placeholders, _resolve_file_template
    template = _resolve_file_template(selected_step.prompt_template)
    needed = extract_placeholders(template)

    context: dict = {}
    col1, col2 = st.columns(2)

    for i, key in enumerate(needed):
        col = col1 if i % 2 == 0 else col2
        # Prefill prior-step outputs with a helpful label
        if key.startswith("prompt_") and key.endswith("_output"):
            default = f"[output from {key}]"
            val = col.text_area(f"`{{{key}}}`", value=default, height=80, key=f"ctx_{key}")
        else:
            # Pre-fill from sample data
            sample = SAMPLE_DATA.get(config.name, [{}])
            default = sample[0].get(key, "") if sample else ""
            val = col.text_input(f"`{{{key}}}`", value=str(default), key=f"ctx_{key}")
        context[key] = val

    st.markdown("---")
    run_col, _ = st.columns([1, 3])
    run_clicked = run_col.button("Run Step", type="primary", use_container_width=True)

    if run_clicked:
        engine = build_engine(config, use_demo)
        with st.spinner(f"Running `{selected_step.id}`..."):
            result = engine.run_step(selected_step, context=context)

        if result.success:
            st.success(f"Step completed in demo mode · {len(result.output)} chars output")
            if result.repair_attempts > 0:
                st.info(f"Validation repair: {result.repair_attempts} attempt(s) used")

            # Try to render as JSON if parseable
            try:
                parsed = json.loads(result.output)
                with st.expander("Output (JSON)", expanded=True):
                    st.json(parsed)
            except (json.JSONDecodeError, ValueError):
                with st.expander("Output (Text)", expanded=True):
                    st.text_area("", value=result.output, height=400, key="step_output")

            # Store in session for use as input to next step
            st.session_state[f"step_output_{selected_step.order}"] = result.output
            st.caption(
                f"Output saved as `{{prompt_{selected_step.order + 1}_output}}` — "
                "available as input to subsequent steps."
            )
        else:
            st.error(f"Step failed: {result.error}")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Batch Runner
# ─────────────────────────────────────────────────────────────────────────────

def render_batch_runner(config: PipelineConfig, use_demo: bool):
    st.header("Batch Runner")
    st.caption(
        "Run the full pipeline on multiple input rows. "
        "Checkpoints are saved after every step — interruptions can be resumed."
    )

    # ── Input source ─────────────────────────────────────────────────────────
    input_mode = st.radio(
        "Input source",
        ["Use sample data", "Upload CSV"],
        horizontal=True,
    )

    rows: list[dict] = []

    if input_mode == "Use sample data":
        sample = SAMPLE_DATA.get(config.name, [])
        if sample:
            st.dataframe(sample, use_container_width=True)
            rows = sample
        else:
            st.warning("No sample data for this pipeline. Please upload a CSV.")

    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            import pandas as pd
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(10), use_container_width=True)
            rows = df.to_dict("records")

            missing = [
                c for c in config.input.required_columns if c not in df.columns
            ]
            if missing:
                st.error(f"CSV is missing required columns: {missing}")
                rows = []

    if not rows:
        st.info("No input rows. Choose sample data or upload a CSV to continue.")
        return

    st.markdown("---")

    # ── Checkpoint status ────────────────────────────────────────────────────
    ckpt_mgr = CheckpointManager(
        config.checkpoint,
        pipeline_name=config.name,
        total_steps=len(config._flat_steps()),
    )
    completed_rows = ckpt_mgr.list_completed_rows()
    pending_rows = [i for i in range(len(rows)) if i not in completed_rows]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", len(rows))
    col2.metric("Already Complete", len(completed_rows))
    col3.metric("Pending", len(pending_rows))

    if completed_rows:
        st.info(
            f"Rows {completed_rows} are already checkpointed. "
            "They will be skipped (results loaded from checkpoint)."
        )
        if st.button("Clear All Checkpoints"):
            ckpt_mgr.clear_all()
            st.success("Checkpoints cleared.")
            st.rerun()

    # ── Run controls ─────────────────────────────────────────────────────────
    run_col, _ = st.columns([1, 3])
    run_clicked = run_col.button(
        "Run Batch",
        type="primary",
        use_container_width=True,
        disabled=len(rows) == 0,
    )

    if run_clicked or "batch_results" in st.session_state:
        if run_clicked:
            st.session_state.pop("batch_results", None)
            _run_batch(config, rows, use_demo)
        _render_batch_results(config, rows)


def _run_batch(config: PipelineConfig, rows: list[dict], use_demo: bool):
    engine = build_engine(config, use_demo)
    steps = config._flat_steps()
    total_ops = len(rows) * len(steps)

    progress_bar = st.progress(0, text="Starting batch...")
    status_placeholder = st.empty()
    results_placeholder = st.empty()

    all_results: list[RowResult] = []
    step_log: list[dict] = []
    ops_done = 0

    ckpt_mgr = CheckpointManager(
        config.checkpoint,
        pipeline_name=config.name,
        total_steps=len(steps),
    )

    for row_idx, row_data in enumerate(rows):
        status_placeholder.info(f"Processing row {row_idx + 1} / {len(rows)}...")

        # Skip completed rows
        if ckpt_mgr.is_complete(row_idx):
            cp = ckpt_mgr.load(row_idx)
            all_results.append(
                RowResult(row_idx=row_idx, success=True, context=cp.context if cp else {})
            )
            ops_done += len(steps)
            progress_bar.progress(ops_done / total_ops, text=f"Row {row_idx + 1} resumed from checkpoint")
            continue

        # Run row step-by-step for granular progress
        resume_order = ckpt_mgr.get_resume_order(row_idx)
        cp = ckpt_mgr.load(row_idx)
        context: dict = {**row_data}
        if cp:
            context.update(cp.context)

        row_failed = False
        for step in config.ordered_steps():
            if isinstance(step, LoopStepConfig):
                ops_done += 1
                continue  # loop steps handled by engine
            if step.order < resume_order:
                ops_done += 1
                continue

            step_result = engine.run_step(step, context=context)
            ops_done += 1

            if step_result.success:
                context[f"prompt_{step.order + 1}_output"] = step_result.output
                ckpt_mgr.save(row_idx, step.id, step.order, context)
                step_log.append({
                    "Row": row_idx,
                    "Step": step.id,
                    "Status": "OK",
                    "Output Preview": step_result.output[:100].replace("\n", " ") + "...",
                })
            else:
                step_log.append({
                    "Row": row_idx,
                    "Step": step.id,
                    "Status": "FAILED",
                    "Output Preview": step_result.error or "Unknown error",
                })
                row_failed = True
                break

            pct = ops_done / total_ops
            progress_bar.progress(
                min(pct, 1.0),
                text=f"Row {row_idx + 1}/{len(rows)} · Step: {step.id}",
            )

            # Live log preview
            if step_log:
                import pandas as pd
                results_placeholder.dataframe(
                    pd.DataFrame(step_log), use_container_width=True, hide_index=True
                )

        all_results.append(
            RowResult(
                row_idx=row_idx,
                success=not row_failed,
                context=context,
            )
        )

    progress_bar.progress(1.0, text="Batch complete!")
    status_placeholder.empty()
    st.session_state["batch_results"] = all_results
    st.session_state["batch_step_log"] = step_log


def _render_batch_results(config: PipelineConfig, rows: list[dict]):
    results: list[RowResult] = st.session_state.get("batch_results", [])
    step_log: list[dict] = st.session_state.get("batch_step_log", [])

    if not results:
        return

    succeeded = sum(1 for r in results if r.success)
    failed = len(results) - succeeded

    col1, col2, col3 = st.columns(3)
    col1.metric("Succeeded", succeeded, delta=None)
    col2.metric("Failed", failed, delta=None)
    col3.metric("Total", len(results))

    if step_log:
        import pandas as pd
        st.subheader("Step-by-Step Results")
        df = pd.DataFrame(step_log)
        # Color code status
        def highlight_status(row):
            color = "background-color: #d4edda" if row["Status"] == "OK" else "background-color: #f8d7da"
            return [color] * len(row)
        st.dataframe(
            df.style.apply(highlight_status, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("Row Outputs")
    for result in results:
        status_icon = "OK" if result.success else "FAILED"
        with st.expander(f"Row {result.row_idx} [{status_icon}]", expanded=False):
            steps = config._flat_steps()
            for step in sorted(steps, key=lambda s: s.order):
                output_key = f"prompt_{step.order + 1}_output"
                output = result.context.get(output_key, "")
                if not output:
                    continue
                st.markdown(f"**{step.name}** (`{step.id}`)")
                try:
                    parsed = json.loads(output)
                    st.json(parsed, expanded=False)
                except (json.JSONDecodeError, ValueError):
                    st.text_area("", value=output, height=150, key=f"out_{result.row_idx}_{step.id}")

    # ── Download ─────────────────────────────────────────────────────────────
    st.markdown("---")
    export = [
        {
            "row_idx": r.row_idx,
            "success": r.success,
            "outputs": {
                f"prompt_{s.order + 1}_output": r.context.get(f"prompt_{s.order + 1}_output", "")
                for s in config._flat_steps()
            },
        }
        for r in results
    ]
    st.download_button(
        label="Download Results (JSON)",
        data=json.dumps(export, indent=2),
        file_name=f"{config.name.lower().replace(' ', '_')}_results.json",
        mime="application/json",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Checkpoint Viewer
# ─────────────────────────────────────────────────────────────────────────────

def render_checkpoint_viewer(config: PipelineConfig):
    st.header("Checkpoint Viewer")
    st.caption("Inspect saved checkpoints and manage resumable batch runs.")

    ckpt_mgr = CheckpointManager(
        config.checkpoint,
        pipeline_name=config.name,
        total_steps=len(config._flat_steps()),
    )

    ckpt_dir = Path(config.checkpoint.directory)
    if not ckpt_dir.exists():
        st.info("No checkpoints directory found yet. Run a batch to create checkpoints.")
        return

    files = sorted(ckpt_dir.glob("*.json"))
    if not files:
        st.info("No checkpoint files found for this pipeline.")
        return

    st.markdown(f"**Checkpoint directory:** `{ckpt_dir}`")
    st.markdown(f"**Files found:** {len(files)}")
    st.markdown("---")

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            row_idx = data.get("row_idx", "?")
            last_step = data.get("last_completed_step", "?")
            last_order = data.get("last_completed_order", -1)
            ts = data.get("timestamp", "")
            total = len(config._flat_steps())
            complete = last_order >= total - 1

            status = "Complete" if complete else f"Step {last_order + 1}/{total}"
            with st.expander(f"Row {row_idx} — {status} — {ts[:19]}"):
                col1, col2 = st.columns(2)
                col1.markdown(f"**Last step:** `{last_step}`")
                col2.markdown(f"**Progress:** {last_order + 1} / {total} steps")

                ctx = data.get("context", {})
                output_keys = [k for k in ctx if k.startswith("prompt_") and k.endswith("_output")]
                if output_keys:
                    st.markdown("**Stored outputs:**")
                    for key in sorted(output_keys):
                        val = ctx[key]
                        preview = val[:200].replace("\n", " ") + ("..." if len(val) > 200 else "")
                        st.caption(f"`{key}`: {preview}")

                if st.button(f"Clear checkpoint for Row {row_idx}", key=f"clear_{row_idx}"):
                    ckpt_mgr.clear(row_idx)
                    st.success(f"Checkpoint for row {row_idx} cleared.")
                    st.rerun()
        except Exception:
            st.warning(f"Could not read {f.name}")

    st.markdown("---")
    if st.button("Clear ALL checkpoints for this pipeline", type="secondary"):
        ckpt_mgr.clear_all()
        st.success("All checkpoints cleared.")
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    config, use_demo = render_sidebar()

    if config is None:
        st.error("Could not load a pipeline config. Check the pipeline_configs/ directory.")
        return

    st.title(f"⚙️ {config.name}")
    if config.description:
        st.caption(config.description)

    tab1, tab2, tab3 = st.tabs(["Step Tester", "Batch Runner", "Checkpoints"])

    with tab1:
        render_step_tester(config, use_demo)

    with tab2:
        render_batch_runner(config, use_demo)

    with tab3:
        render_checkpoint_viewer(config)


if __name__ == "__main__":
    main()
