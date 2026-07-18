# Machine Learning & Agentic AI Projects - IIT Roorkee Summer Training

**Participant:** Sohan Mandal  
**Programme:** Summer Training Programme on Machine Learning & Agentic AI  
**Organized by:** Electronics & ICT Academy, IIT Roorkee

This repository contains three academic projects prepared as part of the IIT Roorkee Summer Training Programme on Machine Learning & Agentic AI. It is created for academic report submission and includes clean project files without virtual environments, caches, trained model binaries, temporary outputs, or oversized/sensitive datasets.

## Projects

### Project 1: Machine Learning Assignment using Decision Tree and XGBoost

Folder: `Project_1_Day18_ML_Assignment/`

This project contains a machine learning notebook for classification and regression workflows. It uses tree-based models including Decision Tree and XGBoost, along with supporting movie classification and regression CSV datasets.

Included files:

- `Sohan_Mandal_Day18_Assignment.ipynb`
- `Movie_classification.csv`
- `Movie_regression.csv`

### Project 2: CrewAI Native Delegation Chat using Streamlit, Ollama, and Agentic AI

Folder: `Project_2_Day17_CrewAI_Streamlit/`

This project implements an agentic AI chat interface using Streamlit and CrewAI. It uses a hierarchical CrewAI setup with a supervisor agent that can delegate work to data science and data analysis specialist agents. The application is configured to use a local Ollama model.

Included files:

- `Sohan_Mandal_Day17.py`
- `app.py`
- `config/agents.yaml`
- `config/tasks.yaml`
- `requirements.txt`

### Project 3: Resume-JD Deep Neural Network Match Scorer

Folder: `Project_3_Resume_JD_Neural_Network/`

This project builds a deep neural network based Resume-JD match scorer. It creates weak, medium, and strong resume-job-description pairs and trains a Siamese-style BiLSTM neural network for match classification.

Included files:

- `Sohan_Mandal_Resume_JD_Deep_Neural_Network.ipynb`
- `src/` training and inference scripts
- `requirements.txt`

Note: The original Day19 `train.jsonl` dataset was not committed because it is approximately 172 MB, exceeds GitHub's normal single-file upload limit, and contains resume-style records with names and email addresses.

## Tools and Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit
- CrewAI
- Ollama
- YAML configuration files

## Basic Run Instructions

### Project 1

```bash
cd Project_1_Day18_ML_Assignment
jupyter notebook Sohan_Mandal_Day18_Assignment.ipynb
```

Install common dependencies if needed:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

### Project 2

```bash
cd Project_2_Day17_CrewAI_Streamlit
pip install -r requirements.txt
streamlit run Sohan_Mandal_Day17.py
```

Before running, make sure Ollama is installed and a local model such as `llama3.2:3b` is available.

### Project 3

```bash
cd Project_3_Resume_JD_Neural_Network
pip install -r requirements.txt
jupyter notebook Sohan_Mandal_Resume_JD_Deep_Neural_Network.ipynb
```

To run the script-based training workflow, place a safe local dataset at `data/train.jsonl`, then run:

```bash
python src/train.py
```

## Repository Purpose

This repository was prepared for academic report submission for the Summer Training Programme on Machine Learning & Agentic AI organized by Electronics & ICT Academy, IIT Roorkee.
