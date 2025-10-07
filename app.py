import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from langchain.schema import HumanMessage
import traceback
from langchain_google_genai import ChatGoogleGenerativeAI
import re  # Import the regex module for robust JSON parsing


# --- JSON Parsing Helper Function ---
def extract_json(text):
    """Robustly extracts a JSON object from a string that might contain markdown or extra text."""
    # Remove markdown code block delimiters (e.g., ```json ... ```)
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


# Initialize LLM

try:
    # Safely retrieve the API key from Streamlit's secrets management
    api_key = st.secrets["GEMINI_API_KEY"]
except KeyError:
    st.error("Gemini API Key not found in Streamlit Secrets. Please configure `GEMINI_API_KEY`.")
    st.stop()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    api_key=api_key
)
# -------------------------
# Agent Functions
# -------------------------
def log_message(role, content):
    st.session_state.conversation_history.append({"role": role, "content": content})


def inspector_agent(df):
    issues = {
        "missing": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "types": df.dtypes.astype(str).to_dict(),
        "unique_counts": {col: df[col].nunique() for col in df.columns}
    }

    # Safer outliers: Skip non-numeric or boolean dtypes
    outliers_dict = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and str(df[col].dtype) not in ['bool', 'boolean']:
            try:
                # Use a more robust outlier detection (e.g., 99th percentile)
                outliers_dict[col] = df[col].quantile(0.99)
            except Exception as e:
                print(f"Outlier calc skipped for {col}: {e}. Using None.")
                outliers_dict[col] = None
        else:
            outliers_dict[col] = None
    issues["outliers"] = outliers_dict

    msg = f"Dataset inspection: {json.dumps(issues, default=str)}. Identify potential issues and suggest what should be fixed, prioritizing encoding for categorical columns like 'road_type', 'lighting', 'weather', and 'time_of_day'."
    log_message("Inspector 🤖", msg)
    return issues


def fixer_agent(issues):
    msg = f"""Inspector found issues: {json.dumps(issues, default=str)}.
Suggest fixes in JSON format. The JSON MUST BE ONLY a dictionary with a key 'suggested_steps' that is a list of steps.
Each step is a dict with 'action' (e.g., 'fill_missing', 'remove_duplicates', 'scale', 'drop_column', 'convert_type', 'encode_nominal', 'encode_ordinal'), 
and other parameters like 'column', 'strategy', 'columns' (list), 'to_type'.
For fill_missing, strategy can be 'mean', 'median', 'mode', 'constant' (with 'fill_value').
For convert_type, 'to_type' like 'float', 'int', 'category'.
For encode_nominal, specify 'column', optional 'prefix' (default: column name), 'drop_first' (bool, default: True).
For encode_ordinal, specify 'column', 'categories' (list of strings in the desired order).
Ensure encoding is suggested for 'road_type', 'lighting', 'weather', and 'time_of_day' where applicable.
**OUTPUT ONLY THE RAW JSON DICTIONARY. DO NOT INCLUDE ANY MARKDOWN (\`\`\`) OR INTRODUCTORY TEXT.**"""
    log_message("Fixer 🤖", msg)
    try:
        response = llm([HumanMessage(content=msg)])
        log_message("Fixer Response 🤖", response.content)

        json_content = extract_json(response.content)
        suggestion = json.loads(json_content)

    except json.JSONDecodeError as e:
        log_message("Fixer Error 🤖",
                    f"Malformed JSON from Fixer: {e}. Content received: {response.content[:200]}... Using empty suggestion.")
        suggestion = {"suggested_steps": []}
    except Exception as e:
        log_message("Fixer Error 🤖", f"Error in Fixer: {str(e)}")
        suggestion = {"suggested_steps": []}
    return suggestion


def reviewer_agent(suggestion):
    msg = f"""Fixer suggested: {json.dumps(suggestion)}.
Review the suggestions. Approve, reject, or modify with reasoning.
The output MUST BE ONLY the final cleaning plan in JSON format: {{'approved_steps': list of step dicts, 'reasoning': '...'}}.
Ensure encoding steps for 'road_type', 'lighting', 'weather', and 'time_of_day' are approved unless invalid.
**OUTPUT ONLY THE RAW JSON DICTIONARY. DO NOT INCLUDE ANY MARKDOWN (\`\`\`) OR INTRODUCTORY TEXT.**"""
    log_message("Reviewer 🤖", msg)
    try:
        response = llm([HumanMessage(content=msg)])
        log_message("Reviewer Response 🤖", response.content)

        json_content = extract_json(response.content)
        review = json.loads(json_content)

        # Defensive fix for common LLM errors in the review stage
        if review and 'approved_steps' in review:
            for step in review['approved_steps']:
                if 'step' in step and 'action' not in step:
                    if step['step'] == 'one_hot_encode':
                        step['action'] = 'encode_nominal'
                    elif step['step'] == 'drop':
                        step['action'] = 'drop_column'
                    del step['step']

    except json.JSONDecodeError as e:
        log_message("Reviewer Error 🤖",
                    f"Malformed JSON from Reviewer: {e}. Content received: {response.content[:200]}... Using original suggestion.")
        review = {"approved_steps": suggestion.get("suggested_steps", []),
                  "reasoning": "Fallback to suggestion due to JSON error. LLM output was malformed."}
    except Exception as e:
        log_message("Reviewer Error 🤖", f"Error in Reviewer: {str(e)}")
        review = {"approved_steps": [], "reasoning": "Error occurred."}
    return review


def execute_step(df, step):
    action = step.get("action")
    try:
        if action == "fill_missing":
            col = step.get("column")
            strategy = step.get("strategy", "mean")
            fill_value = step.get("fill_value") if strategy == "constant" else None
            if col and strategy in ["mean", "median", "most_frequent", "constant"]:
                imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)
                df[[col]] = imputer.fit_transform(df[[col]])
        elif action == "remove_duplicates":
            df = df.drop_duplicates()
        elif action == "scale":
            cols = step.get("columns", [])
            if cols:
                scaler = StandardScaler()
                df[cols] = scaler.fit_transform(df[cols])
        elif action == "drop_column":
            col = step.get("column")
            if col in df.columns:
                df = df.drop(col, axis=1)
        elif action == "convert_type":
            col = step.get("column")
            # Allows for multiple columns if 'column' is not provided but 'columns' is
            cols = step.get("columns", [col] if col else [])
            to_type = step.get("to_type")
            for c in cols:
                if c in df.columns and to_type:
                    if to_type == "category":
                        df[c] = df[c].astype("category")
                    elif to_type in ["float", "int"]:
                        df[c] = pd.to_numeric(df[c], errors="coerce")
                        if to_type == "int":
                            df[c] = df[c].astype(int, errors="ignore")
        elif action == "encode_nominal":
            col = step.get("column")
            prefix = step.get("prefix", col)
            drop_first = step.get("drop_first", True)  # Default to True for reduced multicollinearity
            if col in df.columns:
                df[col] = df[col].astype(str)  # Ensure string type for robustness
                encoded_df = pd.get_dummies(df[col], prefix=prefix, drop_first=drop_first, dtype=int)
                df = pd.concat([df.drop(col, axis=1), encoded_df], axis=1)
        elif action == "encode_ordinal":
            col = step.get("column")
            categories = step.get("categories", [])
            if col in df.columns and categories:
                df[col] = df[col].fillna('missing')  # Robust handling for NaNs
                # Add 'missing' to the categories list for safe encoding
                encoder = OrdinalEncoder(categories=[categories + ['missing']], handle_unknown='use_encoded_value',
                                         unknown_value=-1)
                df[col] = encoder.fit_transform(df[[col]]).flatten()
        return df, True
    except Exception as e:
        log_message("Executor Error 🤖",
                    f"Error executing {action} on column(s) {step.get('column') or step.get('columns')}: {str(e)}")
        return df, False



def executor(df, cleaning_plan):
    """
    Executes the cleaning plan on the working DataFrame copy.
    """
    steps = cleaning_plan.get("approved_steps", [])
    successful_steps = []

    current_df = df  # This df is the working copy created in the Streamlit UI block

    for step in steps:
        # execute_step returns the modified DataFrame, which we reassign for the next step.
        current_df, success = execute_step(current_df, step)
        if success:
            successful_steps.append(step)
        else:
            # Note: We still break on failure to maintain the demonstration pipeline safety,
            # but for true robustness, logging and continuing would be better.
            break

    return current_df, successful_steps


# -------------------------
# Visualization Helpers
# -------------------------

def plot_missing_values(df_before, df_after):
    """Plots missing values heatmaps side-by-side using st.columns for better layout."""
    try:
        col1, col2 = st.columns(2)

        # Plot 1 (Before)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df_before.isnull(), cbar=False, ax=ax, cmap="viridis")
            ax.set_title("Missing Values (Before Cleaning)")
            st.pyplot(fig)

        # Plot 2 (After)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df_after.isnull(), cbar=False, ax=ax, cmap="magma")
            ax.set_title("Missing Values (After Cleaning)")
            st.pyplot(fig)

    except Exception as e:
        st.warning(f"Could not plot missing values: {str(e)}")


def plot_histograms(df_before, df_after):
    """Plots histograms for sample numeric columns side-by-side, checking if the column exists after cleaning."""
    numeric_cols = df_before.select_dtypes(include=['int64', 'float64']).columns
    st.markdown("---")
    st.subheader("Distribution Changes (Histograms)")

    # Iterate over columns present in the original dataset
    for col in numeric_cols[:3]:  # Limit for demo
        try:
            col1, col2 = st.columns(2)

            # --- BEFORE Plot (Always possible if numeric in df_before) ---
            with col1:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.histplot(df_before[col].dropna(), kde=True, ax=ax, color="red")
                ax.set_title(f"Distribution: {col} (Before)")
                st.pyplot(fig)

            # --- AFTER Plot (Only if the column exists in df_after) ---
            with col2:
                if col in df_after.columns:  # CHECK FOR DROPPED COLUMN
                    fig, ax = plt.subplots(figsize=(6, 4))
                    # Ensure dtype is numeric before plotting (may have been scaled)
                    if pd.api.types.is_numeric_dtype(df_after[col]):
                        sns.histplot(df_after[col].dropna(), kde=True, ax=ax, color="green")
                        ax.set_title(f"Distribution: {col} (After)")
                        st.pyplot(fig)
                    else:
                        st.markdown(
                            f"**{col}** type changed to non-numeric after cleaning (type: {df_after[col].dtype}). Skipping 'After' plot.")
                else:
                    st.markdown(f"**{col}** was dropped during cleaning. (No 'After' plot)")

        except Exception as e:
            st.warning(f"Could not plot histogram for {col}: {str(e)}")


def plot_boxplots(df_before, df_after):
    """Plots boxplots for sample numeric columns side-by-side, checking if the column exists after cleaning."""
    numeric_cols = df_before.select_dtypes(include=['int64', 'float64']).columns
    st.markdown("---")
    st.subheader("Outlier Handling (Boxplots)")

    # Iterate over columns present in the original dataset
    for col in numeric_cols[:3]:
        try:
            col1, col2 = st.columns(2)

            # --- BEFORE Plot (Always possible if numeric in df_before) ---
            with col1:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.boxplot(x=df_before[col].dropna(), ax=ax, color="orange")
                ax.set_title(f"Boxplot: {col} (Before)")
                st.pyplot(fig)

            # --- AFTER Plot (Only if the column exists in df_after) ---
            with col2:
                if col in df_after.columns:  # CHECK FOR DROPPED COLUMN
                    fig, ax = plt.subplots(figsize=(6, 4))
                    # Ensure dtype is numeric before plotting (may have been scaled)
                    if pd.api.types.is_numeric_dtype(df_after[col]):
                        sns.boxplot(x=df_after[col].dropna(), ax=ax, color="blue")
                        ax.set_title(f"Boxplot: {col} (After)")
                        st.pyplot(fig)
                    else:
                        st.markdown(
                            f"**{col}** type changed to non-numeric after cleaning (type: {df_after[col].dtype}). Skipping 'After' plot.")
                else:
                    st.markdown(f"**{col}** was dropped during cleaning. (No 'After' plot)")

        except Exception as e:
            st.warning(f"Could not plot boxplot for {col}: {str(e)}")


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Smart Data Cleaning Agent", layout="wide")

st.title("🧹 Smart Data Cleaning Agent")
st.write("Upload your dataset and watch AI agents clean it step by step with checkpoints!")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'df_cleaned' not in st.session_state:
    st.session_state.df_cleaned = None
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []
if 'issues' not in st.session_state:
    st.session_state.issues = None
if 'suggestion' not in st.session_state:
    st.session_state.suggestion = None
if 'review' not in st.session_state:
    st.session_state.review = None
if 'step' not in st.session_state:
    st.session_state.step = 0  # 0: upload, 1: inspected, 2: fixed, 3: reviewed, 4: executed

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file and st.session_state.step == 0:
    try:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.subheader("📊 Raw Data Preview")
        st.dataframe(st.session_state.df.head())
        st.session_state.step = 1
    except Exception as e:
        st.error(f"Error loading CSV: {str(e)}")

# Checkpoint buttons
if st.session_state.step >= 1:
    if st.button("Run Inspector Agent 🔍"):
        with st.spinner("Inspector analyzing..."):
            st.session_state.issues = inspector_agent(st.session_state.df)
        st.session_state.step = 2

if st.session_state.step >= 2:
    if st.button("Run Fixer Agent 🛠️"):
        with st.spinner("Fixer suggesting..."):
            st.session_state.suggestion = fixer_agent(st.session_state.issues)
        st.session_state.step = 3

if st.session_state.step >= 3:
    if st.button("Run Reviewer Agent ✅"):
        with st.spinner("Reviewer evaluating..."):
            st.session_state.review = reviewer_agent(st.session_state.suggestion)
        st.session_state.step = 4


if st.session_state.step >= 4:
    if st.button("Execute Cleaning Plan ⚙️"):
        with st.spinner("Executing cleaning..."):
            try:
                # Create ONE working copy of the DataFrame to operate on.
                df_working_copy = st.session_state.df.copy()

                # Pass the working copy to the executor.
                st.session_state.df_cleaned, successful_steps = executor(
                    df_working_copy,
                    st.session_state.review
                )

                log_message("Executor 🤖", f"Successfully executed steps: {json.dumps(successful_steps)}")
                log_message("Executor 🤖", st.session_state.review.get("reasoning", "No reasoning provided."))
            except Exception as e:
                st.error(f"⚠️ Error during execution: {traceback.format_exc()}")
                st.session_state.df_cleaned = st.session_state.df.copy()

# Display conversation
if st.session_state.conversation_history:
    st.subheader("💬 Agent Conversation")
    with st.expander("Show/Hide Conversation History"):
        for msg in st.session_state.conversation_history:
            st.markdown(f"**{msg['role']}**: {msg['content']}")

# Display results if cleaned
if st.session_state.df_cleaned is not None:
    st.subheader("✨ Cleaned Data Preview")
    st.dataframe(st.session_state.df_cleaned.head())

    st.subheader("📊 Cleaning Summary")

    # Summary of changes in data shape
    col_r, col_c = st.columns(2)

    # Rows
    rows_before = st.session_state.df.shape[0]
    rows_after = st.session_state.df_cleaned.shape[0]
    row_diff = rows_before - rows_after

    col_r.metric("Total Rows", rows_after, delta=f"-{row_diff} dropped", delta_color="inverse")

    # Columns
    cols_before = st.session_state.df.shape[1]
    cols_after = st.session_state.df_cleaned.shape[1]
    col_diff = cols_after - cols_before

    col_c.metric("Total Columns", cols_after, delta=f"{col_diff} {'added' if col_diff > 0 else 'removed'}",
                 delta_color="normal" if col_diff >= 0 else "inverse")

    st.subheader("📉 Before vs After Visualizations")

    st.markdown("#### 1. Missing Values Heatmap")
    plot_missing_values(st.session_state.df, st.session_state.df_cleaned)

    st.markdown("#### 2. Distribution Changes (Histograms)")
    plot_histograms(st.session_state.df, st.session_state.df_cleaned)

    st.markdown("#### 3. Outlier Handling (Boxplots)")
    plot_boxplots(st.session_state.df, st.session_state.df_cleaned)

    # Download button
    st.markdown("---")
    csv = st.session_state.df_cleaned.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Cleaned CSV",
        data=csv,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

# Reset button for new run
if st.button("Reset and Start Over 🔄"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()