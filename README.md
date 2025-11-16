# KYP - Know Your Product 🧾
### AI-Powered Product Review Analysis & Fake Detection

A comprehensive Streamlit web application that analyzes e-commerce product reviews with advanced sentiment analysis, fake review detection, and multi-language support.

---

## 🎯 What is KYP?

**KYP** helps you understand product reviews at scale by:
- 🎭 **Detecting Sentiment** - Fine-tuned BERT classifies reviews as Positive, Neutral, or Negative
- 🚨 **Identifying Fake Reviews** - ML classifier flags suspicious/fake reviews
- 🔑 **Extracting Keywords** - RAKE algorithm extracts important phrases and topics
- 🌍 **Multi-Language Support** - Auto-translates reviews to English
- 📊 **Rich Visualizations** - Interactive charts, word clouds, and statistical summaries

---

## ⚡ Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/Iamsakethh/kyp.git
cd kyp

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# On Windows:
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download ML models (see SETUP_MODELS.md)
# Place bert_model.safetensors in bert_finetuned_3class_final/
# Place fake_model.joblib in model/

# 6. Run the application
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🚀 How to Use

1. **Paste Product URL** - Enter a Flipkart or Amazon product link
2. **Analyze** - Click the analyze button to fetch and process reviews
3. **View Results** - Explore sentiment distribution, fake review flags, and keyword clouds
4. **Export Data** - Download analysis results as CSV

### Supported URLs
- `https://www.flipkart.com/p/...`
- `https://www.amazon.in/...`

---

## 📊 Features in Detail

### 1. **Sentiment Analysis**
- Fine-tuned BERT model (3-class classification)
- Compound sentiment scoring via VADER
- Sentiment distribution visualization
- Positive/Negative trends over time

### 2. **Fake Review Detection**
- Random Forest classifier trained on review features
- Analyzes: text length, word count, capitalization, exclamation marks, rating mismatch
- Confidence scores for each review
- Flagged reviews highlighted with explanations

### 3. **Keyword Extraction**
- RAKE (Rapid Automatic Keyword Extraction) algorithm
- Extracts most frequent and important phrases
- Word cloud visualization
- Topic analysis

### 4. **Multi-Language Support**
- Auto-detection of review language
- Google Translate API integration
- Supports 100+ languages
- Seamless English translation

### 5. **Data Visualization**
- Sentiment distribution (pie/bar charts)
- Fake vs authentic review breakdown
- Word clouds with frequency
- Top keywords table
- Time-series trends

---

## 🏗️ Project Architecture

```
kyp/
├── app.py                           # Main Streamlit application
├── requirements.txt                 # Python dependencies
│
├── bert_finetuned_3class_final/     # BERT sentiment model
│   ├── config.json
│   ├── tokenizer.json
│   ├── vocab.txt
│   └── model.safetensors           # ⚠️ Download separately
│
├── model/
│   └── fake_model.joblib           # ⚠️ Download separately
│
├── data/                           # Training datasets
│   ├── train.csv
│   ├── test.csv
│   └── validation.csv
│
├── README.md                       # This file
└── SETUP_MODELS.md                # Model download instructions
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | Streamlit 1.28+ |
| **Backend** | Python 3.13 |
| **ML Models** | Transformers 4.35+, Scikit-learn 1.3+ |
| **Sentiment** | BERT (3-class), VADER |
| **NLP** | RAKE-NLTK, spaCy, NLTK |
| **Translation** | Deep-Translator (Google Translate) |
| **Web Scraping** | Selenium 4.10+, BeautifulSoup 4.12+ |
| **Data Processing** | Pandas 2.2+, NumPy 1.24+ |
| **Visualization** | Matplotlib 3.8+, WordCloud 1.9+ |

---

## 📦 Dependencies

### Core Dependencies
```
streamlit>=1.28.0              # Web UI framework
transformers>=4.35.0           # BERT model loading
torch>=2.0.0                   # PyTorch backend
scikit-learn>=1.3.0            # ML classifier
```

### Web Scraping
```
selenium>=4.10.0               # Browser automation
webdriver-manager>=4.0.0       # ChromeDriver management
beautifulsoup4>=4.12.2         # HTML parsing
requests>=2.31.0               # HTTP requests
```

### NLP & Translation
```
deep-translator>=1.11.4        # Multi-language translation
langdetect>=1.0.9              # Language detection
vaderSentiment>=3.3.2          # Sentiment scoring
rake-nltk>=1.0.6               # Keyword extraction
nltk>=3.8.0                    # NLP utilities
```

### Data & Visualization
```
pandas>=2.2.0                  # Data manipulation
numpy>=1.24.0                  # Numerical computing
matplotlib>=3.8.0              # Plotting
wordcloud>=1.9.3               # Word cloud generation
```

---

## 🔧 Model Setup

The project uses two large ML models that are **not included in the repository** to keep it lightweight.

### Models Required:
1. **BERT Fine-tuned Model** (~500MB)
   - Location: `bert_finetuned_3class_final/model.safetensors`
   - Purpose: 3-class sentiment classification

2. **Fake Review Detector** (~5MB)
   - Location: `model/fake_model.joblib`
   - Purpose: ML-based fake review detection

### Download Instructions
See **[SETUP_MODELS.md](SETUP_MODELS.md)** for detailed model setup and download options.

---

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| Sentiment Analysis Accuracy | ~88% (on test set) |
| Fake Detection Recall | ~85% |
| Avg. Review Processing Time | 2-5 seconds per batch |
| Max Reviews per Analysis | 500+ |
| BERT Model Load Time | ~10-15 seconds (first run) |

---

## 🔍 Analysis Pipeline

```
User Input (URL)
       ↓
[Web Scraping] - Selenium fetches reviews
       ↓
[Text Preprocessing] - Cleaning & normalization
       ↓
[Language Detection] - Identify review language
       ↓
[Translation] - Convert to English (if needed)
       ↓
[Sentiment Analysis] - BERT + VADER scoring
       ↓
[Fake Detection] - ML classifier evaluation
       ↓
[Keyword Extraction] - RAKE algorithm
       ↓
[Visualization] - Generate charts & insights
       ↓
Results Display
```

---

## 🐛 Known Limitations

1. **Flipkart/Amazon Bot Protection** - Some pages may require visible browser mode
2. **Rate Limiting** - May encounter delays on high-traffic products
3. **Language Support** - Non-English reviews require translation (adds processing time)
4. **Model Size** - BERT model requires ~1GB RAM during inference

---

## 🚀 Future Enhancements

- [ ] Support for Amazon.com (US site)
- [ ] Multi-site aggregation (compare across platforms)
- [ ] Real-time streaming of reviews
- [ ] Custom model fine-tuning UI
- [ ] Export to PDF reports
- [ ] Aspect-based sentiment analysis
- [ ] Review summarization

---

## 📝 License

This project is open source and available under the MIT License.

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 💬 Support & Feedback

For issues, questions, or suggestions:
- Open an [Issue](https://github.com/Iamsakethh/kyp/issues)
- Check existing discussions
- Contact: [@Iamsakethh](https://github.com/Iamsakethh)

---

## 📚 Additional Resources

- [SETUP_MODELS.md](SETUP_MODELS.md) - Detailed model setup guide
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Transformers Library](https://huggingface.co/transformers/)
- [BERT Model Card](https://huggingface.co/bert-base-uncased)

---

<div align="center">

**Made with ❤️ by [@Iamsakethh](https://github.com/Iamsakethh)**

[⭐ Star this repo](#) if you find it helpful!

</div>
