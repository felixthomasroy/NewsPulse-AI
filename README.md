# NewsPulse AI — News Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![LSTM](https://img.shields.io/badge/Model-Bidirectional%20LSTM-green)
![NewsData.io](https://img.shields.io/badge/API-NewsData.io-blue)

## Overview

NewsPulse AI is a deep learning-based news sentiment analysis platform that classifies news headlines into Positive, Negative and Neutral sentiments using a Stacked Bidirectional LSTM neural network.

The application integrates NewsData.io to retrieve recent news articles and provides an interactive Streamlit dashboard for sentiment prediction, visualization and model performance evaluation.

## Features

- Recent news retrieval using NewsData.io.
- Positive, Negative and Neutral sentiment classification.
- Stacked Bidirectional LSTM architecture.
- Interactive sentiment analytics dashboard.
- Country, category, source and date-based filtering.
- Keyword-based news search.
- Custom headline sentiment prediction.
- Individual sentiment probabilities and confidence scores.
- Low-confidence prediction detection.
- Source-wise sentiment analysis.
- Sentiment trends over time.
- CSV report export.
- Model performance evaluation and error analysis.
- Professional light-themed user interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| TensorFlow / Keras | Deep learning model |
| Bidirectional LSTM | Sentiment classification |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation |
| Streamlit | Web interface |
| Plotly | Interactive visualizations |
| Matplotlib & Seaborn | Evaluation graphs |
| Hugging Face | Training dataset |
| NewsData.io | News API |

## Dataset

The model uses the US News Headlines Enriched dataset available on Hugging Face.

- Original records: approximately 143,000
- Input feature: News headline
- Target feature: Sentiment label
- Classes: Positive, Negative and Neutral

Dataset: [US News Headlines Enriched](https://huggingface.co/datasets/dnakhla/us-news-headlines-enriched)

### Data Preprocessing

- Missing value removal
- Text cleaning and normalization
- Duplicate headline removal
- Conflicting label removal
- Tokenization
- Sequence padding
- Stratified dataset splitting
- Class imbalance handling

## Model Architecture

The sentiment classification model uses a Stacked Bidirectional LSTM architecture.

```text
News Headline
      |
Text Preprocessing
      |
Tokenization & Padding
      |
Embedding Layer (128 dimensions)
      |
Bidirectional LSTM (64 units)
      |
Dropout (0.3)
      |
Bidirectional LSTM (32 units)
      |
Dense Layer (64 units, ReLU)
      |
Dropout (0.4)
      |
Dense Layer (32 units, ReLU)
      |
Softmax Output (3 classes)
      |
Positive / Negative / Neutral
```

### Training Configuration

| Parameter | Value |
|---|---|
| Vocabulary limit | 40,000 |
| Maximum sequence length | 25 |
| Embedding dimensions | 128 |
| Maximum epochs | 20 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse Categorical Crossentropy |
| Training split | 80% |
| Validation split | 10% |
| Testing split | 10% |
| Model selection | Validation Macro F1-score |

The training process uses moderated class weights, early stopping, learning rate reduction and model checkpointing.

## Application Modules

### Overview

- Total analyzed articles
- Sentiment summary cards
- News headlines and descriptions
- Confidence indicators
- Search, sorting and pagination
- Original article links

### Analytics

- Sentiment distribution
- Sentiment comparison
- Publication trends
- Source-wise sentiment analysis
- Confidence distribution
- Average confidence by sentiment
- Downloadable CSV reports

### Predict

- Custom headline input
- Sentiment classification
- Individual class probabilities
- Confidence indicators
- Uncertainty warnings

### Model Performance

- Test accuracy
- Macro F1-score
- Confusion matrix
- Training and validation graphs
- Classification report
- Neural network architecture
- Incorrect prediction analysis

## Project Structure

```text
NewsPulse-AI/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── news_dataset.csv
│
├── models/
│   ├── news_sentiment.keras
│   ├── best_model.keras
│   ├── tokenizer.json
│   └── config.json
│
├── results/
│   ├── report.txt
│   ├── confusion_matrix.png
│   ├── training_graph.png
│   ├── training_log.csv
│   └── incorrect_predictions.csv
│
├── download_dataset.py
├── preprocess.py
├── train.py
├── predict.py
├── news_api.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The data, models and results directories are generated locally during dataset preparation and training.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/NewsPulse-AI.git
cd NewsPulse-AI
```

### 2. Create a virtual environment

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the News API

Create an account at [NewsData.io](https://newsdata.io/) and obtain an API key.

Create a `.env` file in the project root.

```env
NEWSDATA_API_KEY=your_api_key_here
```

### 5. Download the dataset

```bash
python download_dataset.py
```

### 6. Train the model

```bash
python train.py
```

### 7. Test the model

```bash
python predict.py
```

### 8. Launch the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Example Predictions

| News Headline | Expected Sentiment |
|---|---|
| Scientists discover promising new cancer treatment | Positive |
| Thousands lose jobs as major company shuts down | Negative |
| Parliament session scheduled for Monday | Neutral |

These examples illustrate expected classifications rather than verified model outputs.

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Balanced accuracy
- Confusion matrix

Actual evaluation results are generated in the `results/` directory after training.

## Future Enhancements

- Attention-based LSTM architecture
- Transformer-based sentiment classification
- Multilingual news analysis
- Headline and article description analysis
- Historical sentiment tracking
- Automated news summaries
- Topic-based sentiment monitoring
- Cloud deployment

## Limitations

- Predictions depend on training dataset quality.
- The model currently analyzes English headlines.
- Confidence scores do not guarantee prediction accuracy.
- News retrieval depends on API availability and subscription limits.
- Complex, ambiguous or sarcastic headlines may be misclassified.

## Acknowledgements

- Hugging Face
- NewsData.io
- TensorFlow
- Streamlit
- Open-source Python community

---

NewsPulse AI — Deep Learning for News Sentiment Intelligence.