# SMS Message Triage System

## SWYNEX Technologies — Artificial Intelligence Internship

**Task 2: Model or API Integration**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-97.49%25-green)

## Project Overview

An AI-powered SMS classification application designed to help
small businesses identify potentially unwanted or fraudulent
messages in shared SMS inboxes.

This project extends Task 1 (AI Problem Design) by integrating
a trained machine-learning pipeline into an interactive
Streamlit application.

The application classifies SMS messages as spam or ham
and displays prediction probabilities to support human review.

## Project Objectives

- Integrate a trained AI model into a functional prototype.
- Classify SMS messages as spam or ham.
- Display model prediction probabilities.
- Evaluate performance against a majority-class baseline.
- Support responsible human decision-making.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Interactive user interface |
| Scikit-learn | Machine learning |
| Pandas | Data preprocessing |
| NumPy | Numerical computing |
| Joblib | Model serialisation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Binary classification |

## Dataset

The project uses the UCI SMS Spam Collection dataset,
which contains 5,574 labelled English SMS messages
before preprocessing.

The dataset contains two classes:

- Ham: legitimate messages.
- Spam: unwanted or potentially deceptive messages.

Missing values and duplicate messages are removed
before model training.

The processed dataset is divided into an 80% training
set and a 20% testing set using stratified sampling.

Dataset source:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## System Architecture

```mermaid
flowchart TD
    A[SMS Message Input] --> B[Streamlit Interface]
    B --> C[TF-IDF Vectorisation]
    C --> D[Logistic Regression Model]
    D --> E[Classification and Probabilities]
    E --> F[Human Review]
```

The TF-IDF vectoriser and Logistic Regression classifier
are combined into a single Scikit-learn pipeline and
serialised using Joblib.

## Model Configuration

- Algorithm: Logistic Regression
- Feature extraction: TF-IDF
- N-gram range: 1–2
- Class weighting: Balanced
- Maximum iterations: 1,000
- Random state: 42
- Baseline: Majority-class DummyClassifier

## Model Evaluation

The model was evaluated on 1,034 held-out SMS messages,
consisting of 903 ham messages and 131 spam messages.

### Baseline vs Trained Model

| Metric | Baseline | Trained Model |
|---|---:|---:|
| Accuracy | 87.33% | 97.49% |
| Spam Precision | 0.00 | 0.91 |
| Spam Recall | 0.00 | 0.89 |
| Spam F1-Score | 0.00 | 0.90 |
| Macro Precision | 0.44 | 0.95 |
| Macro Recall | 0.50 | 0.94 |
| Macro F1-Score | 0.47 | 0.94 |
| Weighted F1-Score | 0.81 | 0.97 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Ham | 0.98 | 0.99 | 0.99 | 903 |
| Spam | 0.91 | 0.89 | 0.90 | 131 |
| Macro Average | 0.95 | 0.94 | 0.94 | 1,034 |
| Weighted Average | 0.97 | 0.97 | 0.97 | 1,034 |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 892 | 11 |
| Spam | 15 | 116 |

### Interpretation

- 892 legitimate messages were correctly classified.
- 116 spam messages were correctly detected.
- 11 legitimate messages were incorrectly flagged.
- 15 spam messages were incorrectly classified as legitimate.
- 1,008 of 1,034 messages were classified correctly.

The model achieved an accuracy improvement of approximately
10.15 percentage points over the majority-class baseline.

## Success Criteria

| Metric | Target | Actual | Status |
|---|---:|---:|---|
| Spam Precision | >=90% | 91.34% | Achieved |
| Spam Recall | >=80% | 88.55% | Achieved |
| Macro F1-Score | >=0.90 | 0.94 | Achieved |
| Outperform Baseline F1 | >0.47 | 0.94 | Achieved |

All four predefined numerical success criteria were achieved
on the held-out test dataset.

## Application Features

- Interactive SMS message input.
- Predefined example messages.
- Real-time machine-learning classification.
- Spam and ham prediction probabilities.
- Empty input validation.
- Human-review recommendations.
- Locally integrated machine-learning model.
- No external API keys required.

## Example Inputs and Expected Outputs

| SMS Message | Expected Output |
|---|---|
| Hi, are we still meeting tomorrow? | Ham |
| Congratulations! Claim your free cash prize now! | Spam |
| Your appointment is confirmed for Monday. | Ham |
| WIN a FREE holiday! Text WIN now! | Spam |
| Your order is ready for collection. | Ham |
| Empty message | Validation warning |

Actual predictions and probabilities are generated
by the trained model when the application is executed.

## Application Screenshot

![SMS Message Triage Application](screenshots/application.png)

## Project Structure

    SWYNEX-Model-or-API-Integration/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── data/
    │   └── SMSSpamCollection
    ├── models/
    │   └── sms_classifier.joblib
    ├── src/
    │   └── train.py
    └── screenshots/
        └── application.png

The raw dataset is excluded from the GitHub repository.
It can be downloaded directly from UCI if retraining
is required.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/neomthembu25-maker/SWYNEX-Model-or-API-Integration.git
```

### 2. Navigate to the project directory

```bash
cd SWYNEX-Model-or-API-Integration
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model (optional)

If the saved model is unavailable, download the dataset
from UCI and place SMSSpamCollection inside the data folder.

```bash
python src/train.py
```

### 5. Launch the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Responsible AI and Limitations

- Predictions support human review rather than automatic
  deletion or blocking.
- The model is trained on English SMS messages.
- Prediction probabilities are estimates, not guarantees.
- False-positive and false-negative predictions are possible.
- The historical dataset may not represent modern
  South African SMS traffic.
- Performance has been evaluated on one held-out test split.
- Real customer messages should not be published.

## Future Improvements

- Explainable AI and influential keyword identification.
- Multilingual SMS classification.
- Batch message processing.
- Model probability calibration.
- Validation on recent and representative SMS datasets.
- Model performance monitoring.
- Public application deployment.

## Key Learnings

- Machine-learning model integration.
- Model evaluation and baseline comparison.
- Handling imbalanced classification datasets.
- Model serialisation using Joblib.
- Interactive application development using Streamlit.
- Responsible AI implementation.

## Conclusion

The project demonstrates the integration of a trained
machine-learning model into an interactive AI application.

The TF-IDF and Logistic Regression pipeline achieved
97.49% accuracy and a macro F1-score of 0.94,
substantially outperforming the majority-class baseline.

The prototype demonstrates the practical application of
machine learning to SMS message triage while maintaining
human oversight.

## Author

**Neo Mthembu**

BCom Statistics | North-West University

- GitHub: https://github.com/neomthembu25-maker
- Portfolio: https://datascienceportfol.io/neomthembu25

## Acknowledgements

- SWYNEX Technologies — Artificial Intelligence Internship
- UCI Machine Learning Repository
- Scikit-learn
- Streamlit
