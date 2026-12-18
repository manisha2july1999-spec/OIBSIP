# Task 4: Email Spam Detection

## Objective
Build a machine learning model that reads a message and classifies it as **Spam** (unwanted scams and ads) or **Ham** (a normal, genuine message), using NLP preprocessing and TF-IDF features.

## Demo
Demo video: [ManishaSingh_Task4_Demo.mp4](demo/ManishaSingh_Task4_Demo.mp4) (2-3 min walkthrough, 1080p)

## Dataset
- **Source:** [SMS Spam Collection Dataset on Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (originally from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)), file `spam.csv`, saved in [`data/`](./data/).
- **Size:** 5,572 messages. After removing **403 duplicates**: **5,169** messages.
- **Columns:** `v1` = label (`ham`/`spam`), `v2` = message text. The 3 extra unnamed columns are dropped. The file is read with `encoding="latin-1"`.
- **Class balance:** 4,516 ham (**87.4%**) and 653 spam (**12.6%**), so the data is imbalanced.

The messages are SMS, but the same pipeline works for emails, since both are short text.

## Preprocessing steps
1. **Lowercase** all text (`FREE` → `free`).
2. **Remove punctuation and numbers** with `re` (keep only letters a-z).
3. **Remove stopwords** using the NLTK English stopword list (`the`, `is`, `you`, ...).
4. **Stemming** with NLTK `PorterStemmer` (`winning`, `wins` → `win`).
5. **TF-IDF vectorisation** with `TfidfVectorizer(max_features=3000)`. It is fit on the training data only.

Example:
```
BEFORE: Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 ...
AFTER : free entri wkli comp win fa cup final tkt st may text fa receiv entri question std txt rate c appli
```

## Other steps
- **Message length:** spam averages **138 characters** vs **70** for ham, and clusters around 130-160 (close to the SMS limit).
- **Stratified 80/20 split** with `random_state=42`: 4,135 train and 1,034 test messages, with 12.6% spam in both.
- **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM (`LinearSVC`).
- **Metrics** (spam = positive class): accuracy, precision, recall, F1, and a confusion matrix for each model.

## Results

| Model | Accuracy | Precision | Recall | F1-score | Spam missed (of 131) | Ham wrongly flagged (of 903) |
|---|---|---|---|---|---|---|
| **Linear SVM** | **0.9845** | 0.9832 | **0.8931** | **0.9360** | **14** | 2 |
| Naive Bayes | 0.9720 | 0.9811 | 0.7939 | 0.8776 | 27 | 2 |
| Logistic Regression | 0.9652 | **1.0000** | 0.7252 | 0.8407 | 36 | **0** |

### Best model: Linear SVM
It has the highest F1-score, recall and accuracy. It catches **117 of 131** spam messages while wrongly flagging only **2 of 903** good messages.

## Discussion: recall vs precision
- **Recall matters** because a **missed spam (false negative) reaches the user's inbox**, where scams and phishing links can trick them. A spam filter's main job is to catch spam.
- **The precision trade-off:** flagging more messages as spam raises recall, but **good messages (false positives) start going to the spam folder**, and the user may miss an OTP, a job offer or a message from family.
- **Accuracy alone is misleading** on imbalanced data: a model that always says "Ham" would already get 87% accuracy. Logistic Regression has 96.5% accuracy and perfect precision, but it lets **more than 1 in 4 spam messages** through.
- Linear SVM gives the best balance: **highest recall (89.3%)** with **precision still at 98.3%**.

**Custom predictions** with `predict_message(text)`: all 4 test messages were classified correctly (2 Spam, 2 Ham).

## How to run
From the repository root:
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
cd DataScience-Task4-EmailSpamDetection
jupyter notebook ManishaSingh_Task4.ipynb
```
Then choose **Kernel → Restart & Run All**. The notebook downloads the NLTK stopword list automatically on the first run. All charts are saved in the [`images/`](./images/) folder.

## Screenshots

**Class distribution**
![Class distribution](images/class_distribution.png)

**Message length: spam vs ham**
![Message length](images/message_length.png)

**Confusion matrices**

| Naive Bayes | Logistic Regression | Linear SVM |
|---|---|---|
| ![NB](images/confusion_matrix_naive_bayes.png) | ![LR](images/confusion_matrix_logistic_regression.png) | ![SVM](images/confusion_matrix_linear_svm.png) |

**Word clouds**

| Spam | Ham |
|---|---|
| ![Spam word cloud](images/wordcloud_spam.png) | ![Ham word cloud](images/wordcloud_ham.png) |
