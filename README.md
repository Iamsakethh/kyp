# Know Your Product (KYP) - Sentiment & Fake Review Analyzer

## 🎯 Overview
KYP is an intelligent web application that analyzes product reviews from e-commerce platforms (Flipkart, Amazon) to:
- **Detect sentiment** (Positive, Neutral, Negative) using fine-tuned BERT
- **Identify fake reviews** using ML classifier
- **Extract keywords** and visualize trends
- **Support multi-language** reviews with auto-translation

## 🚀 Quick Start

```bash
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Run the Streamlit app
streamlit run app.py
```

Then paste a Flipkart or Amazon product URL and analyze reviews!

## 📊 Features

- **Multi-Language Support** - Auto-detects and translates reviews to English
- **Sentiment Analysis** - BERT-based 3-class classifier (Negative, Neutral, Positive)
- **Fake Review Detection** - ML model trained on review features
- **Keyword Extraction** - RAKE algorithm for phrase extraction
- **Data Visualization** - Charts, word clouds, and statistics
- **Web Scraping** - Selenium-based Flipkart/Amazon scraper

## 📁 Project Structure

```
kyp_project/
├── app.py                              # Streamlit UI
├── scraper.py                          # Web scraper (Selenium)
├── analysis.py                         # Review analysis pipeline
├── fake_detection.py                   # Fake review classifier
├── preprocess.py                       # Text processing & translation
├── bert_finetuned_3class_final/        # BERT sentiment model
├── model/fake_model.joblib             # Fake detection model
├── data/                               # Training data
├── venv/                               # Python environment
└── requirements.txt                    # Dependencies
```

## 🛠️ Tech Stack

- **Frontend**: Streamlit (Web UI)
- **Backend**: Python 3.13
- **ML Models**: 
  - BERT (Sentiment Classification)
  - Random Forest (Fake Review Detection)
- **Web Scraping**: Selenium + BeautifulSoup
- **NLP**: Transformers, VADER, RAKE, spaCy
- **Data Processing**: Pandas, NumPy
- **Translation**: Google Translate API
- **Visualization**: Matplotlib, WordCloud

## 📦 Dependencies

All packages in `requirements.txt`:
- streamlit, transformers, torch
- selenium, webdriver-manager, beautifulsoup4
- pandas, numpy, scikit-learn
- vaderSentiment, rake-nltk, wordcloud
- deep-translator, langdetect

## 🎓 How It Works

1. **Input**: User pastes a product URL
2. **Scraping**: Selenium fetches reviews from product page
3. **Preprocessing**: Reviews cleaned and translated to English
4. **Sentiment Analysis**: BERT model classifies sentiment
5. **Fake Detection**: ML model scores fake probability
6. **Visualization**: Results shown as charts and statistics

## 🔧 Configuration

- **BERT Model Path**: `bert_finetuned_3class_final/`
- **Fake Model Path**: `model/fake_model.joblib`
- **Max Reviews per Page**: 20 (configurable)
- **Supported Sites**: Flipkart.com, Amazon.in

## 📈 Performance

- Typical analysis time: 1-3 minutes per 10 reviews
- BERT model size: ~500MB
- Fake detection model: ~2MB
- Supports up to 10 pages of reviews per analysis

## 🤝 Contributing

Fork and submit PRs for improvements!

## 📝 License

Open source - Free to use and modify

---

**Ready to analyze reviews? Run `streamlit run app.py` and start!** 🚀
