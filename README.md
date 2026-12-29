# Bayesian AI-Based Career Guidance Expert System

A Streamlit academic project demonstrating probabilistic career guidance with a small discrete Bayesian Network.

## 1. Features

- Student profile inputs: GPA, programming skill, mathematics skill, interests
- Three career hypotheses: Software Engineering, Artificial Intelligence, Networking & Cybersecurity
- Bayes' theorem for posterior career probabilities
- Conditional independence assumption (Naive Bayes)
- Exact inference
- Approximate inference using likelihood-weighting Monte Carlo sampling
- Bayesian Network structure visualization
- Exact-versus-approximate inference comparison
- Suggested learning next steps

## 2. Requirements

- Windows 10/11
- Python 3.10 or newer
- Internet connection for installing Python packages

## 3. Setup on Windows PowerShell

Open PowerShell in this project folder.

```powershell
py -3 --version
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, run this in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Open the local URL printed by Streamlit, normally:

`http://localhost:8501`

## 4. How the Bayesian model works

The network is a Naive Bayes structure:

`Career -> GPA, Programming, Math, Interest_SE, Interest_AI, Interest_Networking`

Career is the hypothesis node. The six student profile variables are evidence nodes. They are assumed conditionally independent given Career.

The posterior is:

`P(Career | Evidence) = P(Evidence | Career) * P(Career) / P(Evidence)`

Under the conditional-independence assumption:

`P(Evidence | Career) = product(P(Evidence_i | Career))`

The priors and conditional probability tables in `bayesian_engine.py` are illustrative values for demonstrating the method. They are not learned from a real student dataset and must not be presented as validated employment predictions.

## 5. Exact and approximate inference

- Exact: calculates each career's unnormalized posterior as prior multiplied by all observed evidence likelihoods, then normalizes.
- Approximate: uses likelihood-weighting Monte Carlo samples from the career prior and weights each sample by the likelihood of the observed evidence.

## 6. Project structure

```text
bayesian_career_guidance/
│
├── app.py
├── bayesian_engine.py
├── requirements.txt
└── README.md
```

## 7. Suggested demonstration

1. Run the app.
2. Change GPA, programming skill, mathematics skill, and interests.
3. Show how posterior career probabilities change.
4. Select Exact inference and explain Bayes' theorem.
5. Select Approximate inference and vary the number of samples.
6. Explain the Bayesian Network graph and conditional independence.
7. Compare exact and approximate results.

## 8. Limitations and future improvements

- The current CPT values and priors are hand-designed illustrative assumptions.
- Only three broad career categories are modelled.
- The model is not trained or validated on real employment data.
- A future version can learn probability tables from a consented, representative dataset and evaluate calibration and predictive performance.
