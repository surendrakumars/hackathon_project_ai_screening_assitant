"""
LLM module for integrating with Google Gemini API.
Handles API calls, response parsing, and error handling.
"""

import os
from typing import Dict, Optional
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
from .constants import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, ERROR_API_KEY, ERROR_GEMINI_FAILURE
from .prompts import RECRUITER_PROMPT, SUMMARY_PROMPT


class LLMClient:
    """Client for interacting with Google Gemini API."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the LLM client.

        Args:
            api_key: Gemini API key (if None, reads from environment)
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        
        if not self.api_key:
            raise ValueError(ERROR_API_KEY)

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(LLM_MODEL)
        self.temperature = LLM_TEMPERATURE
        self.max_tokens = LLM_MAX_TOKENS

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate_response(self, prompt: str) -> str:
        """
        Generate response from LLM with retry logic.

        Args:
            prompt: Input prompt for the LLM

        Returns:
            Generated response text

        Raises:
            Exception: If API call fails after retries
        """
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            )

            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )

            if response.text:
                return response.text.strip()
            else:
                return "No response generated"

        except Exception as e:
            raise Exception(f"{ERROR_GEMINI_FAILURE}: {str(e)}")

    def analyze_candidate(self, resume_text: str, job_description: str) -> Dict[str, str]:
        """
        Analyze candidate resume against job description.

        Args:
            resume_text: Extracted resume text
            job_description: Job description text

        Returns:
            Dictionary with analysis results
        """
        prompt = RECRUITER_PROMPT.format(
            resume_text=resume_text,
            job_description=job_description
        )

        try:
            response = self.generate_response(prompt)
            return self._parse_analysis_response(response)
        except Exception as e:
            return {
                'strengths': 'Analysis failed',
                'weaknesses': 'Analysis failed',
                'missing_skills': 'Analysis failed',
                'recommendation': 'Analysis failed',
                'interview_questions': 'Analysis failed'
            }

    def generate_summary(self, candidate_data: Dict, job_description: str) -> str:
        """
        Generate professional recruiter summary for candidate.

        Args:
            candidate_data: Candidate data dictionary
            job_description: Job description text

        Returns:
            Generated summary text
        """
        name = candidate_data.get('name', 'Candidate')
        skills = candidate_data.get('skills', 'Not specified')
        experience = candidate_data.get('experience', 'Not specified')
        overall_score = candidate_data.get('overall_score', 0)

        prompt = SUMMARY_PROMPT.format(
            name=name,
            skills=skills,
            experience=experience,
            overall_score=overall_score,
            job_description=job_description
        )

        try:
            return self.generate_response(prompt)
        except Exception as e:
            return f"Summary generation failed: {str(e)}"

    def _parse_analysis_response(self, response: str) -> Dict[str, str]:
        """
        Parse LLM analysis response into structured format.

        Args:
            response: Raw LLM response text

        Returns:
            Dictionary with parsed analysis sections
        """
        sections = {
            'strengths': 'Not specified',
            'weaknesses': 'Not specified',
            'missing_skills': 'Not specified',
            'recommendation': 'Not specified',
            'interview_questions': 'Not specified'
        }

        lines = response.split('\n')
        current_section = None
        current_content = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            lower_line = line.lower()

            if 'strength' in lower_line and ':' in line:
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'strengths'
                current_content = [line.split(':', 1)[1].strip()]
            elif 'weakness' in lower_line and ':' in line:
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'weaknesses'
                current_content = [line.split(':', 1)[1].strip()]
            elif 'missing skill' in lower_line and ':' in line:
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'missing_skills'
                current_content = [line.split(':', 1)[1].strip()]
            elif 'recommendation' in lower_line and ':' in line:
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'recommendation'
                current_content = [line.split(':', 1)[1].strip()]
            elif 'interview question' in lower_line and ':' in line:
                if current_section:
                    sections[current_section] = '\n'.join(current_content).strip()
                current_section = 'interview_questions'
                current_content = [line.split(':', 1)[1].strip()]
            elif current_section:
                current_content.append(line)

        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()

        return sections

    def generate_interview_questions(self, resume_text: str, 
                                      job_description: str,
                                      num_questions: int = 5) -> str:
        """
        Generate interview questions for candidate.

        Args:
            resume_text: Extracted resume text
            job_description: Job description text
            num_questions: Number of questions to generate

        Returns:
            Generated interview questions
        """
        prompt = f"""
        Based on the following resume and job description, generate {num_questions} specific interview questions.

        Resume:
        {resume_text}

        Job Description:
        {job_description}

        Generate questions that test:
        1. Technical skills
        2. Problem-solving abilities
        3. Cultural fit
        4. Experience relevance
        5. Future potential

        Format each question on a new line.
        """

        try:
            return self.generate_response(prompt)
        except Exception as e:
            return f"Question generation failed: {str(e)}"
