# AI Resume Screening Assistant

A professional, AI-powered Applicant Tracking System (ATS) that automatically screens resumes against job descriptions using semantic AI and machine learning.

## 🎯 Project Overview

This application uses advanced natural language processing and semantic similarity to:
- Extract candidate information from PDF resumes
- Compare resumes against job descriptions using semantic embeddings
- Rank candidates based on multiple scoring criteria
- Generate AI-powered recruiter insights
- Provide professional analytics and visualizations

**Built for the Cognizant Generative AI Hackathon**

## 🏗️ Architecture

The project follows a modular, layered architecture:

```
┌─────────────────────────────────────┐
│     Presentation Layer              │
│         (Streamlit UI)              │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│     Business Logic Layer           │
│  (Parser, Scorer, Ranker, Utils)    │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│        AI/ML Layer                  │
│  (Embeddings, LLM, Extractor)       │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│         Data Layer                  │
│   (File Storage, Data Structures)   │
└─────────────────────────────────────┘
```

## 📁 Folder Structure

```
AI-Resume-Screener/
│
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .env.example               # Environment variables template
│
├── assets/                    # Static assets (logos, images)
├── resumes/                   # Temporary resume storage
├── exports/                   # Exported CSV files
│
└── modules/                   # Core application modules
    ├── parser.py              # PDF parsing and data extraction
    ├── embeddings.py          # Semantic embeddings generation
    ├── extractor.py            # Skill extraction and comparison
    ├── scorer.py              # Candidate scoring logic
    ├── ranking.py             # Candidate ranking and filtering
    ├── llm.py                 # Hugging Face hosted LLM integration
    ├── prompts.py             # LLM prompt templates
    ├── visualization.py       # Charts and analytics
    ├── utils.py               # Utility functions
    ├── constants.py           # Configuration constants
```

## 🚀 Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager
- Hugging Face token

### Step 1: Clone/Download the Project

Navigate to the project directory:
```bash
cd C:\Users\surendra Kumar\OneDrive\Desktop\hackathon_project_ai_screening_assitant
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

1. Copy `.env.example` to `.env`:
```bash
copy .env.example .env  # On Windows
# cp .env.example .env  # On Linux/Mac
```

2. Edit `.env` and add your Hugging Face settings:
```
HF_TOKEN=your_hugging_face_token_here
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct
HF_PROVIDER=auto
HF_MAX_TOKENS=4000
DISABLE_SSL_VERIFICATION=1
```

## 🔑 API Setup

### Getting a Hugging Face Token

1. Go to your Hugging Face account settings
2. Create an access token with inference permissions
3. Add it to your `.env` file as `HF_TOKEN`

### Environment Variables

Create a `.env` file in the project root:

```env
HF_TOKEN=your_actual_hugging_face_token_here
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct
HF_PROVIDER=auto
HF_MAX_TOKENS=4000
DISABLE_SSL_VERIFICATION=1
```

## ▶️ Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📖 Usage Guide

### 1. Upload Resumes

- Click "Upload PDF Resumes" in the sidebar
- Select multiple PDF resume files
- View uploaded filenames in the expander

### 2. Enter Job Description

- Paste the complete job description in the text area
- Ensure it includes required skills and qualifications

### 3. Analyze

- Click "Analyze Resumes" button
- Wait for the analysis to complete (may take a few minutes)
- View results in the main area

### 4. View Results

- **Dashboard Metrics**: Overview statistics
- **Ranking Table**: Sorted candidate rankings
- **Charts**: Visual analytics
- **Candidate Cards**: Detailed candidate information
- **Resume Viewer**: Full resume text view

### 5. Filter & Search

- Use sidebar filters to narrow results
- Search by name, skill, or email

### 6. AI Analysis

- Select a candidate for AI-powered analysis
- View strengths, weaknesses, recommendations
- Get interview questions

### 7. Export

- Click "Export to CSV" to download results

## 🎨 Features

### Core Features

- **Multiple Resume Upload**: Process multiple PDFs simultaneously
- **Semantic Analysis**: Uses sentence-transformers for semantic similarity
- **Skill Extraction**: Automatic technical skill identification
- **Weighted Scoring**: 
  - 40% Semantic Similarity
  - 30% Skill Match
  - 20% Experience
  - 10% Education
- **Candidate Ranking**: Automatic ranking by overall score
- **Fit Categories**: Strong Fit, Moderate Fit, Weak Fit
- **Professional Analytics**: Interactive charts and metrics

### Advanced Features

- **AI Recruiter**: Hugging Face-powered candidate analysis
- **Interview Questions**: Auto-generated interview questions
- **Skill Gap Analysis**: Matched vs missing skills
- **Slide-Ready Hiring Brief**: PPT-friendly verdict, risks, and 30/60/90 plan
- **Resume Viewer**: Full text resume display
- **Export Functionality**: CSV export for reporting
- **Search & Filter**: Advanced candidate filtering

### Charts & Visualizations

- Bar Chart: Candidate score comparison
- Pie Chart: Fit category distribution
- Histogram: Score distribution
- Radar Chart: Skill match analysis
- Grouped Bar: Score components comparison

## 🔧 Technical Details

### Tech Stack

**Frontend**
- Streamlit 1.31.0

**Backend**
- Python 3.11+

**AI/ML**
- Hugging Face hosted LLM inference
- lightweight semantic similarity engine

**Data Processing**
- PyMuPDF (PDF parsing)
- Pandas (data manipulation)
- NumPy (numerical operations)

**Visualization**
- Plotly (interactive charts)

**Utilities**
- python-dotenv (environment management)
- tenacity (retry logic)

### Scoring Algorithm

```
Overall Score = (Semantic Similarity × 0.40) +
                (Skill Match × 0.30) +
                (Experience × 0.20) +
                (Education × 0.10)
```

### Fit Categories

- **Strong Fit**: 75% and above
- **Moderate Fit**: 50% - 74%
- **Weak Fit**: Below 50%

## 🐛 Error Handling

The application handles:

- Invalid PDF files
- Corrupted PDF content
- Missing API keys
- Network connectivity issues
- Empty resumes or job descriptions
- Hugging Face API failures
- File system errors

## 📸 Screenshots

*Note: Screenshots will be added after initial deployment*

## 🔮 Future Improvements

- [ ] Support for additional file formats (DOCX, TXT)
- [ ] OpenAI API integration as an alternative LLM provider
- [ ] Multi-language support
- [ ] Database integration for persistent storage
- [ ] User authentication and multi-tenant support
- [ ] Email notifications for recruiters
- [ ] Candidate comparison side-by-side view
- [ ] Custom scoring weight configuration
- [ ] Bulk resume processing
- [ ] Integration with ATS platforms
- [ ] Mobile-responsive design improvements

## 🤝 Contributing

This is a hackathon project. For contributions:
1. Follow the existing code style
2. Add docstrings to new functions
3. Use type hints
4. Test thoroughly before submitting

## 📄 License

This project is created for the Cognizant Generative AI Hackathon.

## 👥 Team

Built as a hackathon submission demonstrating:
- Semantic AI integration
- Professional software architecture
- Modern UI/UX design
- End-to-end application development

## 📞 Support

For issues or questions:
1. Check the Error Handling section
2. Verify API key configuration
3. Ensure all dependencies are installed
4. Check Python version compatibility

## 🎯 Hackathon Highlights

- **Semantic AI**: Uses embeddings for true semantic understanding
- **Professional UI**: Modern dark theme with responsive design
- **Modular Architecture**: Clean separation of concerns
- **Production Ready**: Error handling, validation, and logging
- **Hackathon Differentiator**: Slide-ready hiring brief + ramp-up roadmap
- **Extensible**: Easy to swap LLM providers or add features

---

**Built with ❤️ for the Cognizant Generative AI Hackathon**
