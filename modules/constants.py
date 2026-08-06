"""
Constants module for AI Resume Screening Assistant.
Contains configuration constants, scoring weights, and file paths.
"""

from pathlib import Path
from typing import Final

# Project Paths
BASE_DIR: Final[Path] = Path(__file__).parent.parent
MODULES_DIR: Final[Path] = BASE_DIR / "modules"
ASSETS_DIR: Final[Path] = BASE_DIR / "assets"
RESUMES_DIR: Final[Path] = BASE_DIR / "resumes"
EXPORTS_DIR: Final[Path] = BASE_DIR / "exports"

# Scoring Weights
SEMANTIC_WEIGHT: Final[float] = 0.40
SKILL_MATCH_WEIGHT: Final[float] = 0.30
EXPERIENCE_WEIGHT: Final[float] = 0.20
EDUCATION_WEIGHT: Final[float] = 0.10

# Score Thresholds
STRONG_FIT_THRESHOLD: Final[float] = 75.0
MODERATE_FIT_THRESHOLD: Final[float] = 50.0
WEAK_FIT_THRESHOLD: Final[float] = 0.0

# Embedding Model
EMBEDDING_MODEL: Final[str] = "all-MiniLM-L6-v2"

# LLM Configuration
LLM_MODEL: Final[str] = "gemini-pro"
LLM_TEMPERATURE: Final[float] = 0.7
LLM_MAX_TOKENS: Final[int] = 1024

# Hugging Face Configuration
HF_MODEL: Final[str] = "meta-llama/Llama-3.1-8B-Instruct"
HF_PROVIDER: Final[str] = "auto"
HF_MAX_TOKENS: Final[int] = 4000
HF_TEMPERATURE: Final[float] = 0.7
HF_TOP_P: Final[float] = 0.9

# File Extensions
PDF_EXTENSION: Final[str] = ".pdf"
CSV_EXTENSION: Final[str] = ".csv"

# UI Constants
MAX_JD_LENGTH: Final[int] = 5000
MAX_RESUME_SIZE_MB: Final[int] = 10
SUMMARY_MAX_WORDS: Final[int] = 120

# Default Values
DEFAULT_NOT_FOUND: Final[str] = "Not Found"
DEFAULT_SCORE: Final[float] = 0.0

# Skill Categories
TECHNICAL_SKILLS: Final[list] = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "redis",
    "react", "angular", "vue", "nodejs", "django", "flask", "fastapi",
    "docker", "kubernetes", "aws", "azure", "gcp", "terraform",
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
    "git", "ci/cd", "agile", "scrum", "jira", "linux", "bash"
]

# Education Levels
EDUCATION_LEVELS: Final[dict] = {
    "PhD": 4,
    "Master's": 3,
    "Bachelor's": 2,
    "Associate's": 1,
    "High School": 0.5
}

# Experience Levels (in years)
EXPERIENCE_LEVELS: Final[dict] = {
    "Senior": 5,
    "Mid": 3,
    "Junior": 1,
    "Entry": 0
}

# Chart Colors
CHART_COLORS: Final[list] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
]

# Error Messages
ERROR_INVALID_PDF: Final[str] = "Invalid PDF file"
ERROR_EMPTY_RESUME: Final[str] = "Empty resume content"
ERROR_EMPTY_JD: Final[str] = "Job description cannot be empty"
ERROR_API_KEY: Final[str] = "API key not found"
ERROR_GEMINI_FAILURE: Final[str] = "Gemini API call failed"
ERROR_NO_INTERNET: Final[str] = "No internet connection"

# Success Messages
SUCCESS_ANALYSIS: Final[str] = "Analysis completed successfully"
SUCCESS_EXPORT: Final[str] = "Data exported successfully"
