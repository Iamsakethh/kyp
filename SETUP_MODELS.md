# Setting Up Models Locally

The KYP project uses two large ML models that are excluded from the Git repository to keep it lightweight.

## Models Required

### 1. BERT Fine-tuned Sentiment Model
**Location:** `bert_finetuned_3class_final/`
**Size:** ~500MB
**Status in repo:** Config files included, model weights excluded

### 2. Fake Review Detection Model  
**Location:** `model/fake_model.joblib`
**Size:** ~5MB
**Status in repo:** Excluded

## Setup Instructions

### Option 1: Download from Releases (Recommended)
Check the GitHub releases page for model downloads:
- `bert_model.safetensors` - Download and place in `bert_finetuned_3class_final/`
- `fake_model.joblib` - Download and place in `model/`

### Option 2: Train Models Yourself
If models aren't available in releases, train them locally:

```bash
# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Train fake detection model
python train_fake_model.py

# Fine-tune BERT (requires GPU, optional)
# Contact maintainer for training scripts
```

### Option 3: Use Pre-trained Alternatives
The app can work with huggingface models by modifying `app.py`:

```python
# Instead of loading local BERT model
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
pipeline = transformers.pipeline("sentiment-analysis", model=model_name)
```

## Verification

After placing models, verify setup:

```bash
python -c "
import joblib
import transformers
print('BERT config:', open('bert_finetuned_3class_final/config.json').read()[:50])
print('Fake model loads:', joblib.load('model/fake_model.joblib'))
"
```

## Data Files

Training data CSVs are also excluded but can be obtained from:
- `data/train.csv` - Full training dataset
- `data/test.csv` - Test set
- `data/reviews.csv` - Raw reviews

Contact the repository maintainer for access or use the scraper to generate new data.

---

**Ready to run the app?**
```bash
streamlit run app.py
```
