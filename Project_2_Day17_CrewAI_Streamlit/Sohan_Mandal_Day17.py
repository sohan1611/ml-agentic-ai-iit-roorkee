from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st
import yaml
from crewai import Agent, Crew, LLM, Process, Task


st.set_page_config(
    page_title="CrewAI Delegation Chat",
    page_icon="🤖",
    layout="wide",
)


BASE_DIR = Path(__file__).parent
CONFIG_DIR = BASE_DIR / "config"
AGENTS_YAML_PATH = CONFIG_DIR / "agents.yaml"
TASKS_YAML_PATH = CONFIG_DIR / "tasks.yaml"

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "llama3.2:3b"


def load_yaml_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_configs():
    agents_config = load_yaml_file(AGENTS_YAML_PATH)
    tasks_config = load_yaml_file(TASKS_YAML_PATH)
    return agents_config, tasks_config


def get_ollama_models(base_url: str) -> List[str]:
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()

        data = response.json()
        models = [model.get("name") for model in data.get("models", [])]

        return [model for model in models if model]

    except Exception:
        return []


def build_llm(model_name: str, base_url: str, temperature: float) -> LLM:
    return LLM(
        model=f"ollama/{model_name}",
        base_url=base_url,
        temperature=temperature,
    )


def build_agent_from_yaml(agent_key: str, agents_config: Dict[str, Any], llm: LLM) -> Agent:
    cfg = agents_config[agent_key]

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        llm=llm,
        verbose=bool(cfg.get("verbose", True)),
        allow_delegation=bool(cfg.get("allow_delegation", False)),
        max_iter=int(cfg.get("max_iter", 5)),
        max_retry_limit=int(cfg.get("max_retry_limit", 2)),
        respect_context_window=True,
        use_system_prompt=True,
    )


def build_chat_history(messages: List[Dict[str, str]]) -> str:
    lines = []

    for message in messages[-10:]:
        role = message.get("role", "unknown").upper()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def build_manager_task(tasks_config: Dict[str, Any], chat_history: str, user_prompt: str) -> Task:
    cfg = tasks_config["analytics_manager_task"]

    return Task(
        description=cfg["description"].format(
            chat_history=chat_history,
            user_prompt=user_prompt,
        ),
        expected_output=cfg["expected_output"],
    )


def extract_result_text(result: Any) -> str:
    if result is None:
        return ""

    for attr in ("raw", "final_output", "output"):
        value = getattr(result, attr, None)
        if value:
            return str(value)

    return str(result)


def run_delegation_crew(
    user_prompt: str,
    chat_history: str,
    agents_config: Dict[str, Any],
    tasks_config: Dict[str, Any],
    model_name: str,
    base_url: str,
    temperature: float,
) -> str:
    llm = build_llm(
        model_name=model_name,
        base_url=base_url,
        temperature=temperature,
    )

    supervisor_agent = build_agent_from_yaml(
        agent_key="supervisor_agent",
        agents_config=agents_config,
        llm=llm,
    )

    data_scientist_agent = build_agent_from_yaml(
        agent_key="data_scientist_agent",
        agents_config=agents_config,
        llm=llm,
    )

    data_analyst_agent = build_agent_from_yaml(
        agent_key="data_analyst_agent",
        agents_config=agents_config,
        llm=llm,
    )

    manager_task = build_manager_task(
        tasks_config=tasks_config,
        chat_history=chat_history,
        user_prompt=user_prompt,
    )

    crew = Crew(
        agents=[
            data_scientist_agent,
            data_analyst_agent,
        ],
        tasks=[
            manager_task,
        ],
        manager_agent=supervisor_agent,
        process=Process.hierarchical,
        verbose=True,
    )

    result = crew.kickoff()
    return extract_result_text(result)


try:
    agents_config, tasks_config = load_configs()
except Exception as e:
    st.error("Config loading failed.")
    st.code(str(e))
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.title("⚙️ CrewAI Delegation Settings")

    ollama_base_url = st.text_input(
        "Ollama Base URL",
        value=DEFAULT_OLLAMA_BASE_URL,
    )

    available_models = get_ollama_models(ollama_base_url)

    if available_models:
        default_index = (
            available_models.index(DEFAULT_MODEL_NAME)
            if DEFAULT_MODEL_NAME in available_models
            else 0
        )

        selected_model = st.selectbox(
            "Ollama Model",
            options=available_models,
            index=default_index,
        )

        st.success("Ollama connected")

    else:
        selected_model = st.text_input(
            "Ollama Model Name",
            value=DEFAULT_MODEL_NAME,
        )

        st.warning("Ollama not detected or no local models found.")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
    )

    st.divider()

    st.subheader("🤖 Agents")

    for key, cfg in agents_config.items():
        with st.expander(cfg.get("name", key)):
            st.write(f"**Key:** `{key}`")
            st.write(f"**Role:** {cfg.get('role')}")
            st.write(f"**Delegation:** `{cfg.get('allow_delegation')}`")
            st.caption(cfg.get("description", ""))


st.title("🤖 CrewAI Native Delegation Chat")

st.markdown(
    """
### Team Setup

This app uses **CrewAI hierarchical delegation**.

- **Supervisor Agent** manages the team.
- **Data Scientist Agent** handles ML, AI, statistics, forecasting, and modeling.
- **Data Analyst Agent** handles SQL, dashboards, KPIs, EDA, Excel, and reporting.
"""
)

st.info(f"Running with Ollama model `{selected_model}` at `{ollama_base_url}`")


for message in st.session_state.messages:
    role = message.get("role")
    content = message.get("content")

    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)

    elif role == "assistant":
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(content)


user_prompt = st.chat_input("Ask your analytics crew...")

if user_prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_prompt)

    chat_history = build_chat_history(st.session_state.messages)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Supervisor Agent is delegating the task..."):
            try:
                response = run_delegation_crew(
                    user_prompt=user_prompt,
                    chat_history=chat_history,
                    agents_config=agents_config,
                    tasks_config=tasks_config,
                    model_name=selected_model,
                    base_url=ollama_base_url,
                    temperature=temperature,
                )

                st.markdown(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response,
                    }
                )

            except Exception as e:
                st.error("CrewAI delegation failed.")
                st.code(str(e))