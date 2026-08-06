"""
Scorer module for calculating candidate scores.
Computes weighted scores based on semantic similarity, skill match, experience, and education.
"""

from typing import Dict
import re
from .constants import (
    SEMANTIC_WEIGHT, SKILL_MATCH_WEIGHT, EXPERIENCE_WEIGHT, EDUCATION_WEIGHT,
    EDUCATION_LEVELS, EXPERIENCE_LEVELS, DEFAULT_SCORE, DEFAULT_NOT_FOUND,
    STRONG_FIT_THRESHOLD, MODERATE_FIT_THRESHOLD
)


class CandidateScorer:
    """Scorer for calculating candidate match scores."""

    def __init__(self):
        """Initialize the candidate scorer."""
        self.semantic_weight = SEMANTIC_WEIGHT
        self.skill_weight = SKILL_MATCH_WEIGHT
        self.experience_weight = EXPERIENCE_WEIGHT
        self.education_weight = EDUCATION_WEIGHT

    def extract_years_of_experience(self, experience_text: str) -> float:
        """
        Extract years of experience from experience text.

        Args:
            experience_text: Experience section text

        Returns:
            Years of experience as float
        """
        if not experience_text or experience_text == DEFAULT_NOT_FOUND:
            return 0.0

        patterns = [
            r'(\d+)\+?\s*years?',
            r'(\d+)\+?\s*yr',
            r'experience[:\s]*(\d+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, experience_text.lower())
            if match:
                return float(match.group(1))

        return 0.0

    def extract_education_level(self, education_text: str) -> float:
        """
        Extract education level score from education text.

        Args:
            education_text: Education section text

        Returns:
            Education level score
        """
        if not education_text or education_text == DEFAULT_NOT_FOUND:
            return 0.0

        education_lower = education_text.lower()

        for level, score in EDUCATION_LEVELS.items():
            if level.lower() in education_lower:
                return float(score)

        return 0.0

    def calculate_experience_score(self, experience_years: float, 
                                    required_years: float = 3.0) -> float:
        """
        Calculate experience score based on years of experience.

        Args:
            experience_years: Candidate's years of experience
            required_years: Required years of experience (default 3)

        Returns:
            Experience score (0 to 100)
        """
        if required_years == 0:
            return 100.0 if experience_years > 0 else 0.0

        ratio = experience_years / required_years
        score = min(100.0, ratio * 100)
        return round(score, 2)

    def calculate_education_score(self, education_level: float) -> float:
        """
        Calculate education score based on education level.

        Args:
            education_level: Education level score

        Returns:
            Education score (0 to 100)
        """
        max_score = max(EDUCATION_LEVELS.values())
        if max_score == 0:
            return 0.0

        score = (education_level / max_score) * 100
        return round(score, 2)

    def calculate_overall_score(self, semantic_score: float,
                                 skill_match_score: float,
                                 experience_score: float,
                                 education_score: float) -> float:
        """
        Calculate overall weighted score.

        Args:
            semantic_score: Semantic similarity score (0 to 100)
            skill_match_score: Skill match percentage (0 to 100)
            experience_score: Experience score (0 to 100)
            education_score: Education score (0 to 100)

        Returns:
            Overall weighted score (0 to 100)
        """
        overall = (
            (semantic_score * self.semantic_weight) +
            (skill_match_score * self.skill_weight) +
            (experience_score * self.experience_weight) +
            (education_score * self.education_weight)
        )
        return round(overall, 2)

    def get_fit_category(self, overall_score: float) -> str:
        """
        Determine fit category based on overall score.

        Args:
            overall_score: Overall candidate score

        Returns:
            Fit category label
        """
        if overall_score >= STRONG_FIT_THRESHOLD:
            return "Strong Fit"
        elif overall_score >= MODERATE_FIT_THRESHOLD:
            return "Moderate Fit"
        else:
            return "Weak Fit"

    def calculate_candidate_scores(self, resume_data: Dict,
                                    semantic_score: float,
                                    skill_match_score: float,
                                    required_experience: float = 3.0) -> Dict[str, float]:
        """
        Calculate all scores for a candidate.

        Args:
            resume_data: Parsed resume data
            semantic_score: Semantic similarity score
            skill_match_score: Skill match percentage
            required_experience: Required years of experience

        Returns:
            Dictionary containing all calculated scores
        """
        experience_text = resume_data.get('experience', DEFAULT_NOT_FOUND)
        education_text = resume_data.get('education', DEFAULT_NOT_FOUND)

        experience_years = self.extract_years_of_experience(experience_text)
        education_level = self.extract_education_level(education_text)

        experience_score = self.calculate_experience_score(experience_years, required_experience)
        education_score = self.calculate_education_score(education_level)
        overall_score = self.calculate_overall_score(
            semantic_score, skill_match_score, experience_score, education_score
        )
        fit_category = self.get_fit_category(overall_score)

        return {
            'semantic_score': semantic_score,
            'skill_match_score': skill_match_score,
            'experience_score': experience_score,
            'education_score': education_score,
            'overall_score': overall_score,
            'fit_category': fit_category,
            'experience_years': experience_years,
            'education_level': education_level
        }
