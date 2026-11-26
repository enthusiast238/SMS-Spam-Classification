# SMS Spam Classification with a 1% False-Alarm Constraint

A machine learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** while maximizing spam detection and keeping the false-alarm rate at or below **1%**.

## Project Overview

Traditional spam filters often focus on overall accuracy. However, a spam filter must also avoid incorrectly blocking legitimate messages.

This project addresses that challenge by comparing two machine learning approaches:

- **Multinomial Naive Bayes + CountVectorizer**
- **Logistic Regression + TF-IDF**

Instead of relying on the default classification threshold of 0.5, we evaluate different thresholds on validation data and select the one that maximizes spam recall while satisfying the 1% false-alarm constraint.

## Objectives

- Classify SMS messages into Spam and Ham.
- Compare Multinomial Naive Bayes and Logistic Regression.
- Prevent data leakage during dataset splitting.
- Maximize spam recall while maintaining a false-alarm rate (FAR) of at most 1%.
- Evaluate the selected model on an unseen test dataset.

## Dataset

**SMS Spam Collection Dataset – UCI Machine Learning Repository**

The dataset contains SMS messages labelled as:
- `ham` – Legitimate messages.
- `spam` – Unwanted or spam messages.

| Description | Count |
|---|---:|
| Original messages | 5,572 |
| Ham messages | 4,825 |
| Spam messages | 747 |
| Exact duplicates removed | 403 |
| Final records | 5,169 |

The dataset contains two columns: `label` and `message`.

Download the dataset from the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

Place the extracted `SMSSpamCollection` file in the same directory as the notebook before running it.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Project Workflow

### 1. Data Loading

Load the SMS Spam Collection dataset using Pandas and assign the appropriate column names.

### 2. Data Preprocessing

- Remove exact duplicate records.
- Convert messages to lowercase for normalization.
- Remove leading and trailing whitespace.
- Standardize repeated whitespace.
- Create normalized message keys to identify equivalent messages.

The original message text is retained for model training.

### 3. Train, Validation and Test Split

The dataset is divided using a stratified 80:10:10 split.

| Dataset | Number of messages |
|---|---:|
| Training | 4,135 |
| Validation | 517 |
| Testing | 517 |

Normalized message keys are grouped before splitting to prevent equivalent messages from appearing in different partitions.

A split audit confirms that there is no normalized-key overlap between the three sets.

### 4. Baseline Evaluation

A simple baseline is created by predicting every message as Ham.

Although this baseline achieves approximately 87.43% accuracy, its spam recall is 0%.

This demonstrates why accuracy alone is not sufficient for evaluating an imbalanced spam-classification problem.

### 5. Model 1: Multinomial Naive Bayes

- Feature extraction: CountVectorizer
- Classifier: Multinomial Naive Bayes

CountVectorizer converts SMS messages into numerical word-frequency features. Multinomial Naive Bayes uses these features to estimate whether a message belongs to the spam or ham class.

### 6. Model 2: Logistic Regression

- Feature extraction: TF-IDF Vectorizer
- Classifier: Logistic Regression

TF-IDF represents messages using word-importance scores. Logistic Regression learns feature weights and produces probability estimates for spam classification.

### 7. Decision Threshold Optimization

The default classification threshold is 0.5. However, it may not provide the best balance for our objective.

We test different thresholds on validation data and calculate:

**False-Alarm Rate (FAR)**

`FAR = FP / (FP + TN)`

**Spam Recall**

`Recall = TP / (TP + FN)`

The selection objective is:

**Maximize Spam Recall subject to FAR ≤ 1%.**

For each model, we select the threshold with the highest recall among those satisfying the false-alarm constraint. If recall is tied, a lower FAR is preferred.

### 8. Final Model Selection

| Model | Selected Threshold | Spam Recall | FAR | Spam Precision |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.4614 | 95.38% | 0.44% | 96.88% |
| Logistic Regression | 0.3280 | 93.85% | 0.66% | 95.31% |

**Selected Model: Multinomial Naive Bayes**

Naive Bayes achieves higher validation recall with a lower false-alarm rate.

The selected model and threshold are then frozen before evaluating the test set.

## Final Test Results

The final evaluation is performed on 517 previously unseen messages.

| Metric | Result |
|---|---:|
| Selected Model | Multinomial Naive Bayes |
| Decision Threshold | 0.4614 |
| Accuracy | 98.26% |
| Spam Precision | 98.28% |
| Spam Recall | 87.69% |
| F1-Score | 92.68% |
| False-Alarm Rate | 0.22% |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 451 | 1 |
| Spam | 8 | 57 |

Where:

- **True Positive (TP):** 57 spam messages correctly detected.
- **True Negative (TN):** 451 legitimate messages correctly classified.
- **False Positive (FP):** 1 legitimate message incorrectly classified as spam.
- **False Negative (FN):** 8 spam messages incorrectly classified as legitimate.

### Final Result

The selected Naive Bayes model achieves a test false-alarm rate of **0.22%**, which satisfies the project's maximum allowed false-alarm rate of 1%.

It achieves 87.69% spam recall on the unseen test set.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the project directory

```bash
cd YOUR_REPOSITORY
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

### 4. Download the dataset

Download the SMS Spam Collection dataset from UCI and place the extracted `SMSSpamCollection` file in the project directory.

### 5. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook and run the cells sequentially.

## Key Concepts Demonstrated

- Text preprocessing and normalization
- Data cleaning and duplicate removal
- Stratified train-validation-test splitting
- Data leakage prevention
- Bag-of-Words representation
- TF-IDF feature extraction
- Multinomial Naive Bayes
- Logistic Regression
- Probability-based classification
- Decision threshold optimization
- Precision, Recall, F1-score and FAR
- Confusion matrix evaluation

## Limitations

- The test dataset contains only 65 spam messages, so test recall has some sampling uncertainty.
- The dataset is relatively old and contains messages from limited geographic sources.
- Spam patterns can change over time.
- The model requires evaluation on newer and more diverse SMS data before real-world deployment.

## Future Improvements

- Train and evaluate using larger, more recent SMS datasets.
- Explore additional machine learning models.
- Experiment with improved text preprocessing and feature extraction.
- Evaluate probability calibration.
- Monitor model performance and false-alarm rates over time.
- Develop a simple web application for interactive SMS classification.

## Conclusion

This project demonstrates that selecting an appropriate decision threshold is important when building a spam detection system under a strict false-alarm constraint.

By comparing Multinomial Naive Bayes and Logistic Regression, we selected Naive Bayes based on its validation performance.

The final model achieved **98.26% accuracy and a 0.22% false-alarm rate** on the unseen test set, satisfying the project's 1% false-alarm requirement.

---

**Project Focus:** Machine Learning | Natural Language Processing | Text Classification | Spam Detection

**Author:** Anupam Maji

**GitHub:** [enthusiast238](https://github.com/enthusiast238)