"""
Ranking module for ranking candidates based on their scores.
Generates ranking tables and candidate recommendations.
"""

from typing import List, Dict, Any
import pandas as pd
from .constants import DEFAULT_NOT_FOUND


class CandidateRanker:
    """Ranker for sorting and ranking candidates based on scores."""

    def __init__(self):
        """Initialize the candidate ranker."""
        pass

    def rank_candidates(self, candidates_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank candidates by overall score in descending order.

        Args:
            candidates_data: List of candidate data with scores

        Returns:
            Ranked list of candidates
        """
        ranked = sorted(
            candidates_data,
            key=lambda x: x.get('overall_score', 0),
            reverse=True
        )

        for idx, candidate in enumerate(ranked, 1):
            candidate['rank'] = idx

        return ranked

    def generate_ranking_table(self, ranked_candidates: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Generate a pandas DataFrame for the ranking table.

        Args:
            ranked_candidates: List of ranked candidate data

        Returns:
            DataFrame with ranking information
        """
        table_data = []

        for candidate in ranked_candidates:
            missing_skills = candidate.get('missing_skills', [DEFAULT_NOT_FOUND])
            missing_str = ', '.join(missing_skills) if isinstance(missing_skills, list) else str(missing_skills)

            row = {
                'Rank': candidate.get('rank', 0),
                'Candidate': candidate.get('name', DEFAULT_NOT_FOUND),
                'Overall Score': candidate.get('overall_score', 0),
                'Semantic Score': candidate.get('semantic_score', 0),
                'Skill Match': candidate.get('skill_match_score', 0),
                'Experience': candidate.get('experience_score', 0),
                'Education': candidate.get('education_score', 0),
                'Missing Skills': missing_str,
                'Recommendation': candidate.get('fit_category', 'Unknown')
            }
            table_data.append(row)

        df = pd.DataFrame(table_data)
        return df

    def filter_candidates(self, candidates: List[Dict[str, Any]],
                         min_score: float = 0.0,
                         education_level: str = None,
                         min_experience: float = 0.0,
                         required_skills: List[str] = None) -> List[Dict[str, Any]]:
        """
        Filter candidates based on criteria.

        Args:
            candidates: List of candidate data
            min_score: Minimum overall score
            education_level: Required education level
            min_experience: Minimum years of experience
            required_skills: Required skills

        Returns:
            Filtered list of candidates
        """
        filtered = candidates

        if min_score > 0:
            filtered = [c for c in filtered if c.get('overall_score', 0) >= min_score]

        if education_level:
            filtered = [c for c in filtered if education_level.lower() in c.get('education', '').lower()]

        if min_experience > 0:
            filtered = [c for c in filtered if c.get('experience_years', 0) >= min_experience]

        if required_skills:
            filtered = [
                c for c in filtered
                if any(skill.lower() in c.get('skills', '').lower() for skill in required_skills)
            ]

        return filtered

    def search_candidates(self, candidates: List[Dict[str, Any]],
                          search_term: str) -> List[Dict[str, Any]]:
        """
        Search candidates by name, skill, or email.

        Args:
            candidates: List of candidate data
            search_term: Search term

        Returns:
            List of matching candidates
        """
        if not search_term or not search_term.strip():
            return candidates

        search_lower = search_term.lower()
        results = []

        for candidate in candidates:
            name = candidate.get('name', '').lower()
            email = candidate.get('email', '').lower()
            skills = candidate.get('skills', '').lower()

            if (search_lower in name or
                search_lower in email or
                search_lower in skills):
                results.append(candidate)

        return results

    def get_top_candidates(self, candidates: List[Dict[str, Any]], 
                           top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Get top N candidates by score.

        Args:
            candidates: List of candidate data
            top_n: Number of top candidates to return

        Returns:
            List of top N candidates
        """
        ranked = self.rank_candidates(candidates)
        return ranked[:top_n]

    def generate_summary_stats(self, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate summary statistics for candidates.

        Args:
            candidates: List of candidate data

        Returns:
            Dictionary with summary statistics
        """
        if not candidates:
            return {
                'total_candidates': 0,
                'highest_score': 0,
                'average_score': 0,
                'lowest_score': 0,
                'strong_fit_count': 0,
                'moderate_fit_count': 0,
                'weak_fit_count': 0
            }

        scores = [c.get('overall_score', 0) for c in candidates]
        strong_fit = len([c for c in candidates if c.get('fit_category') == 'Strong Fit'])
        moderate_fit = len([c for c in candidates if c.get('fit_category') == 'Moderate Fit'])
        weak_fit = len([c for c in candidates if c.get('fit_category') == 'Weak Fit'])

        return {
            'total_candidates': len(candidates),
            'highest_score': max(scores),
            'average_score': round(sum(scores) / len(scores), 2),
            'lowest_score': min(scores),
            'strong_fit_count': strong_fit,
            'moderate_fit_count': moderate_fit,
            'weak_fit_count': weak_fit
        }
