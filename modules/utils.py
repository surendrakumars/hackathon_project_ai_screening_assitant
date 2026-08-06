"""
Utils module for shared utility functions.
Provides file operations, text processing, and validation utilities.
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from .constants import (
    RESUMES_DIR, EXPORTS_DIR, CSV_EXTENSION, PDF_EXTENSION,
    ERROR_EMPTY_JD, MAX_JD_LENGTH, DEFAULT_NOT_FOUND
)


class FileUtils:
    """Utility class for file operations."""

    @staticmethod
    def ensure_directories() -> None:
        """Ensure all required directories exist."""
        RESUMES_DIR.mkdir(parents=True, exist_ok=True)
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def save_uploaded_file(uploaded_file, target_dir: Path = RESUMES_DIR) -> str:
        """
        Save uploaded file to target directory.

        Args:
            uploaded_file: Streamlit uploaded file object
            target_dir: Target directory path

        Returns:
            Path to saved file
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / uploaded_file.name

        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())

        return str(file_path)

    @staticmethod
    def export_to_csv(data: List[Dict[str, Any]], 
                      filename: str = "candidate_rankings.csv") -> str:
        """
        Export candidate data to CSV file.

        Args:
            data: List of candidate data dictionaries
            filename: Output filename

        Returns:
            Path to exported CSV file
        """
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        file_path = EXPORTS_DIR / filename

        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False)

        return str(file_path)

    @staticmethod
    def clean_temp_files() -> None:
        """Clean temporary files from directories."""
        if RESUMES_DIR.exists():
            for file in RESUMES_DIR.iterdir():
                if file.is_file():
                    file.unlink()


class TextUtils:
    """Utility class for text processing."""

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean and normalize text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        text = text.strip()
        text = ' '.join(text.split())
        return text

    @staticmethod
    def truncate_text(text: str, max_length: int = MAX_JD_LENGTH) -> str:
        """
        Truncate text to maximum length.

        Args:
            text: Input text
            max_length: Maximum length

        Returns:
            Truncated text
        """
        if not text:
            return ""

        if len(text) <= max_length:
            return text

        return text[:max_length] + "..."

    @staticmethod
    def validate_job_description(jd: str) -> bool:
        """
        Validate job description is not empty.

        Args:
            jd: Job description text

        Returns:
            True if valid, False otherwise
        """
        if not jd or not jd.strip():
            return False

        cleaned = TextUtils.clean_text(jd)
        return len(cleaned) > 10

    @staticmethod
    def format_skills_list(skills: List[str]) -> str:
        """
        Format skills list for display.

        Args:
            skills: List of skills

        Returns:
            Formatted string
        """
        if not skills or skills == [DEFAULT_NOT_FOUND]:
            return DEFAULT_NOT_FOUND

        return ', '.join(skills)

    @staticmethod
    def extract_filename(file_path: str) -> str:
        """
        Extract filename from file path.

        Args:
            file_path: Full file path

        Returns:
            Filename only
        """
        return Path(file_path).name


class ValidationUtils:
    """Utility class for validation operations."""

    @staticmethod
    def validate_pdf_file(file_path: str) -> bool:
        """
        Validate file is a PDF.

        Args:
            file_path: Path to file

        Returns:
            True if PDF, False otherwise
        """
        return file_path.lower().endswith(PDF_EXTENSION)

    @staticmethod
    def validate_email(email: str) -> bool:
        """
        Validate email format.

        Args:
            email: Email address

        Returns:
            True if valid, False otherwise
        """
        if not email or email == DEFAULT_NOT_FOUND:
            return False

        import re
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return re.match(pattern, email) is not None

    @staticmethod
    def validate_score(score: float) -> bool:
        """
        Validate score is within valid range.

        Args:
            score: Score value

        Returns:
            True if valid, False otherwise
        """
        return 0 <= score <= 100


class DataUtils:
    """Utility class for data operations."""

    @staticmethod
    def merge_candidate_data(resume_data: Dict[str, Any],
                              scores: Dict[str, Any],
                              skill_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge candidate data from different sources.

        Args:
            resume_data: Parsed resume data
            scores: Calculated scores
            skill_analysis: Skill analysis results

        Returns:
            Merged candidate data
        """
        merged = resume_data.copy()
        merged.update(scores)
        merged.update(skill_analysis)

        return merged

    @staticmethod
    def filter_sensitive_data(candidate_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove sensitive data for display purposes.

        Args:
            candidate_data: Full candidate data

        Returns:
            Filtered candidate data
        """
        filtered = candidate_data.copy()
        sensitive_keys = ['raw_text', 'phone']

        for key in sensitive_keys:
            if key in filtered:
                del filtered[key]

        return filtered

    @staticmethod
    def get_candidate_summary(candidate_data: Dict[str, Any]) -> str:
        """
        Generate brief candidate summary.

        Args:
            candidate_data: Candidate data

        Returns:
            Summary string
        """
        name = candidate_data.get('name', DEFAULT_NOT_FOUND)
        score = candidate_data.get('overall_score', 0)
        fit = candidate_data.get('fit_category', 'Unknown')

        return f"{name} - Score: {score}% ({fit})"


class ConfigUtils:
    """Utility class for configuration operations."""

    @staticmethod
    def load_env_variables() -> Dict[str, str]:
        """
        Load environment variables.

        Returns:
            Dictionary of environment variables
        """
        from dotenv import load_dotenv
        load_dotenv(override=False)

        return {
            'HF_TOKEN': os.getenv('HF_TOKEN', ''),
        }

    @staticmethod
    def check_api_key() -> bool:
        """
        Check if API key is configured.

        Returns:
            True if configured, False otherwise
        """
        from dotenv import load_dotenv
        load_dotenv(override=False)

        api_key = os.getenv('HF_TOKEN')
        return bool(api_key and api_key.strip())
