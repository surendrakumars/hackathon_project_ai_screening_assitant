"""
Extractor module for skill extraction and comparison.
Extracts technical skills from resumes and compares them against job description skills.
"""

from typing import List, Dict, Tuple
from .constants import TECHNICAL_SKILLS, DEFAULT_NOT_FOUND


class SkillExtractor:
    """Extractor for technical skills from resume and job description text."""

    def __init__(self):
        """Initialize the skill extractor with technical skills vocabulary."""
        self.technical_skills = TECHNICAL_SKILLS

    def extract_skills_from_text(self, text: str) -> List[str]:
        """
        Extract technical skills from given text.

        Args:
            text: Input text (resume or job description)

        Returns:
            List of found technical skills
        """
        if not text or not text.strip():
            return []

        text_lower = text.lower()
        found_skills = []

        for skill in self.technical_skills:
            if skill.lower() in text_lower:
                found_skills.append(skill)

        return found_skills

    def extract_jd_skills(self, job_description: str) -> List[str]:
        """
        Extract required skills from job description.

        Args:
            job_description: Job description text

        Returns:
            List of required skills from JD
        """
        return self.extract_skills_from_text(job_description)

    def extract_resume_skills(self, resume_text: str) -> List[str]:
        """
        Extract skills from resume text.

        Args:
            resume_text: Resume text content

        Returns:
            List of skills found in resume
        """
        return self.extract_skills_from_text(resume_text)

    def compare_skills(self, resume_skills: List[str], 
                       jd_skills: List[str]) -> Dict[str, List[str]]:
        """
        Compare resume skills against job description skills.

        Args:
            resume_skills: Skills extracted from resume
            jd_skills: Skills required in job description

        Returns:
            Dictionary with matched, missing, and additional skills
        """
        resume_skills_lower = [skill.lower() for skill in resume_skills]
        jd_skills_lower = [skill.lower() for skill in jd_skills]

        matched_skills = []
        missing_skills = []
        additional_skills = []

        for jd_skill in jd_skills:
            if jd_skill.lower() in resume_skills_lower:
                matched_skills.append(jd_skill)
            else:
                missing_skills.append(jd_skill)

        for resume_skill in resume_skills:
            if resume_skill.lower() not in jd_skills_lower:
                additional_skills.append(resume_skill)

        return {
            'matched': matched_skills if matched_skills else [DEFAULT_NOT_FOUND],
            'missing': missing_skills if missing_skills else [DEFAULT_NOT_FOUND],
            'additional': additional_skills if additional_skills else [DEFAULT_NOT_FOUND]
        }

    def calculate_skill_match_score(self, resume_skills: List[str],
                                     jd_skills: List[str]) -> float:
        """
        Calculate skill match percentage.

        Args:
            resume_skills: Skills from resume
            jd_skills: Required skills from JD

        Returns:
            Skill match score (0 to 100)
        """
        if not jd_skills:
            return 0.0

        comparison = self.compare_skills(resume_skills, jd_skills)
        matched_count = len([s for s in comparison['matched'] if s != DEFAULT_NOT_FOUND])
        total_required = len(jd_skills)

        if total_required == 0:
            return 0.0

        match_percentage = (matched_count / total_required) * 100
        return round(match_percentage, 2)

    def get_skill_gap_analysis(self, resume_skills: List[str],
                                 jd_skills: List[str]) -> Dict[str, any]:
        """
        Generate comprehensive skill gap analysis.

        Args:
            resume_skills: Skills from resume
            jd_skills: Required skills from JD

        Returns:
            Dictionary with skill analysis metrics
        """
        comparison = self.compare_skills(resume_skills, jd_skills)
        match_score = self.calculate_skill_match_score(resume_skills, jd_skills)

        return {
            'matched_skills': comparison['matched'],
            'missing_skills': comparison['missing'],
            'additional_skills': comparison['additional'],
            'skill_match_score': match_score,
            'total_resume_skills': len(resume_skills),
            'total_jd_skills': len(jd_skills),
            'matched_count': len([s for s in comparison['matched'] if s != DEFAULT_NOT_FOUND]),
            'missing_count': len([s for s in comparison['missing'] if s != DEFAULT_NOT_FOUND])
        }
