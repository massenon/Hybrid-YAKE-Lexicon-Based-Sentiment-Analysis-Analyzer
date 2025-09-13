# Hybrid YAKE-Lexicon Based Sentiment Analysis Analyzer

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![Django Version](https://img.shields.io/badge/django-5.2-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

This system is the practical implementation of a powerful tool for transforming raw and unstructured user feedback, primarily from the mHealth (mobile health) field, into a prioritized list of actionable software requirements. This repository contains the complete source code and associated artifacts for the Ph.D. research project, "Development of an Automated Software Features Extraction and Classification Model from Mobile App User Reviews."

---

### **Key Model Features**

#### Automated Feature Extraction
Uses the YAKE! algorithm, N-gram analysis, and a domain-specific lexicon to identify and evaluate relevant software features.

#### Multilingual Analysis
Automatically detects the language of each review to apply appropriate linguistic models, ensuring robust, cross-lingual analysis.

#### Requirements Classification
Employs K-Means clustering on semantic vectors to group features and classify them as Functional Requirements (FR) or Non-Functional Requirements (NFR).

#### Data-Driven Prioritization
Integrates statistical relevance, user sentiment, and frequency to calculate a final importance score and assign a priority level to each requirement.

---

### **Conceptual View**

The model operates as a multi-stage pipeline, transforming raw reviews into prioritized requirements.

### **Tech Stack**

*   **Backend:** Python 3.8, Django
*   **AI & NLP:** YAKE, Gensim (for Word2Vec), scikit-learn (for K-Means), vaderSentiment, langdetect
*   **Data Handling:** Pandas
*   **Frontend:** HTML, Pico.css, Chart.js

---

### **Setup and Installation**

To ensure full reproducibility, follow these steps to set up the project locally.

**1. Clone the Repository:**
```bash
git clone https://github.com/massenon/Hybrid-YAKE-Lexicon-Based-Sentiment-Analysis-Analyzer.git
cd Hybrid-YAKE-Lexicon-Based-Sentiment-Analysis-Analyzer
```

**2. Create and Activate a Virtual Environment (Windows):**
```bash
py -m venv venv
venv\Scripts\activate```

**3. Install Dependencies:**
```bash
pip install -r requirements.txt
```

**4. Download the Word2Vec Model:**
The K-Means clustering requires a pre-trained Word2Vec model. Download the `GoogleNews-vectors-negative300.bin.gz` file and place it inside the `/models/` directory.
*   *A common download link can be found via a web search for the model name.*

**5. Run Django Migrations:**
```bash
py manage.py migrate
```

**6. Run the Development Server:**
```bash
py manage.py runserver
```
The application will be available at `http://127.0.0.1:8000/`.

---

### **Usage**

1.  Navigate to the homepage, which explains the project's goals.
2.  Use the sidebar to go to the **"Upload New Data"** page.
3.  Upload a `.txt` or `.xlsx` file containing user reviews.
4.  Optionally, upload a benchmark file with ground truth labels to enable the dynamic **Confusion Matrix** report.
5.  Navigate to the **"Interactive Analyzer"** to run the step-by-step pipeline or visit the other pages to generate dynamic evaluation reports based on your data.

### **Data and Reproducibility**

This repository includes the following to ensure the research is reproducible:
*   `/data/`: This directory contains the full domain-specific mHealth lexicon in all four languages and the anonymized dataset IDs used for the evaluation.
*   `/analyzer/services.py`: Contains the complete implementation of the Hybrid YAKE-Lexicon model and all evaluation logic.
