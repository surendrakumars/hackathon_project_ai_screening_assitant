"""
Parser module for extracting structured data from PDF resumes.
Uses pypdf for PDF text extraction and regex patterns for data parsing.
"""

import re
from typing import Dict, List, Optional
from pypdf import PdfReader
from .constants import DEFAULT_NOT_FOUND, ERROR_INVALID_PDF, ERROR_EMPTY_RESUME


class ResumeParser:
    """Parser for extracting candidate information from PDF resumes."""

    def __init__(self):
        """Initialize the resume parser with regex patterns."""
        self.email_pattern = re.compile(
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        )
        self.phone_pattern = re.compile(
            r'[\+]?[(]?[0-9]{3}[)]?[-\s\.]?[0-9]{3}[-\s\.]?[0-9]{4,6}'
        )
        self.linkedin_pattern = re.compile(
            r'linkedin\.com/in/[a-zA-Z0-9-]+'
        )
        self.github_pattern = re.compile(
            r'github\.com/[a-zA-Z0-9-]+'
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text content from PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text content

        Raises:
            ValueError: If PDF is invalid or empty
        """
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()

            if not text.strip():
                raise ValueError(ERROR_EMPTY_RESUME)

            return text
        except Exception as e:
            raise ValueError(f"{ERROR_INVALID_PDF}: {str(e)}")

    def extract_name(self, text: str) -> str:
        """
        Extract candidate name from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted name or DEFAULT_NOT_FOUND
        """
        lines = text.split('\n')
        for line in lines[:5]:
            line = line.strip()
            if line and len(line.split()) >= 2 and len(line) < 50:
                if not any(char.isdigit() for char in line):
                    if '@' not in line and 'http' not in line:
                        return line
        return DEFAULT_NOT_FOUND

    def extract_email(self, text: str) -> str:
        """
        Extract email address from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted email or DEFAULT_NOT_FOUND
        """
        match = self.email_pattern.search(text)
        return match.group() if match else DEFAULT_NOT_FOUND

    def extract_phone(self, text: str) -> str:
        """
        Extract phone number from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted phone or DEFAULT_NOT_FOUND
        """
        match = self.phone_pattern.search(text)
        return match.group() if match else DEFAULT_NOT_FOUND

    def extract_linkedin(self, text: str) -> str:
        """
        Extract LinkedIn profile URL from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted LinkedIn URL or DEFAULT_NOT_FOUND
        """
        match = self.linkedin_pattern.search(text)
        return f"https://{match.group()}" if match else DEFAULT_NOT_FOUND

    def extract_github(self, text: str) -> str:
        """
        Extract GitHub profile URL from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted GitHub URL or DEFAULT_NOT_FOUND
        """
        match = self.github_pattern.search(text)
        return f"https://{match.group()}" if match else DEFAULT_NOT_FOUND

    def extract_skills(self, text: str) -> List[str]:
        """
        Extract technical skills from resume text.

        Args:
            text: Resume text content

        Returns:
            List of extracted skills
        """
        from .constants import TECHNICAL_SKILLS
        text_lower = text.lower()
        found_skills = []
        for skill in TECHNICAL_SKILLS:
            if skill.lower() in text_lower:
                found_skills.append(skill)
        return found_skills if found_skills else [DEFAULT_NOT_FOUND]

    def extract_education(self, text: str) -> str:
        """
        Extract education information from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted education or DEFAULT_NOT_FOUND
        """
        education_keywords = ['education', 'degree', 'university', 'college', 'bachelor', 'master', 'phd']
        text_lower = text.lower()
        lines = text.split('\n')

        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in education_keywords):
                context = '\n'.join(lines[max(0, i-1):min(len(lines), i+3)])
                if context.strip():
                    return context.strip()[:200]

        return DEFAULT_NOT_FOUND

    def extract_experience(self, text: str) -> str:
        """
        Extract work experience from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted experience or DEFAULT_NOT_FOUND
        """
        experience_keywords = ['experience', 'work', 'employment', 'job', 'position']
        text_lower = text.lower()
        lines = text.split('\n')

        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in experience_keywords):
                context = '\n'.join(lines[i:min(len(lines), i+10)])
                if context.strip():
                    return context.strip()[:500]

        return DEFAULT_NOT_FOUND

    def extract_projects(self, text: str) -> str:
        """
        Extract project information from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted projects or DEFAULT_NOT_FOUND
        """
        project_keywords = ['project', 'portfolio', 'work']
        text_lower = text.lower()
        lines = text.split('\n')

        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in project_keywords):
                context = '\n'.join(lines[i:min(len(lines), i+8)])
                if context.strip():
                    return context.strip()[:400]

        return DEFAULT_NOT_FOUND

    def extract_certifications(self, text: str) -> str:
        """
        Extract certifications from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted certifications or DEFAULT_NOT_FOUND
        """
        cert_keywords = ['certification', 'certificate', 'certified', 'aws', 'google', 'microsoft']
        text_lower = text.lower()
        lines = text.split('\n')

        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in cert_keywords):
                context = '\n'.join(lines[max(0, i-1):min(len(lines), i+3)])
                if context.strip():
                    return context.strip()[:300]

        return DEFAULT_NOT_FOUND

    def extract_languages(self, text: str) -> str:
        """
        Extract languages from resume text.

        Args:
            text: Resume text content

        Returns:
            Extracted languages or DEFAULT_NOT_FOUND
        """
        lang_keywords = ['language', 'languages', 'fluent', 'native', 'english', 'spanish', 'french', 'german']
        text_lower = text.lower()
        lines = text.split('\n')

        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in lang_keywords):
                context = '\n'.join(lines[max(0, i-1):min(len(lines), i+3)])
                if context.strip():
                    return context.strip()[:200]

        return DEFAULT_NOT_FOUND

    def parse_resume(self, pdf_path: str) -> Dict[str, str]:
        """
        Parse complete resume and extract all information.

        Args:
            pdf_path: Path to the PDF resume file

        Returns:
            Dictionary containing all extracted information
        """
        text = self.extract_text_from_pdf(pdf_path)

        return {
            'name': self.extract_name(text),
            'email': self.extract_email(text),
            'phone': self.extract_phone(text),
            'linkedin': self.extract_linkedin(text),
            'github': self.extract_github(text),
            'skills': ', '.join(self.extract_skills(text)),
            'education': self.extract_education(text),
            'experience': self.extract_experience(text),
            'projects': self.extract_projects(text),
            'certifications': self.extract_certifications(text),
            'languages': self.extract_languages(text),
            'raw_text': text
        }
