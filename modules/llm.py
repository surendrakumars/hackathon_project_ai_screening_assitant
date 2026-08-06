"""
LLM module for integrating with Google Gemini API and Hugging Face.
Handles API calls, response parsing, and error handling.
"""

import os
from typing import Dict, Optional
import google.generativeai as genai
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from tenacity import retry, stop_after_attempt, wait_exponential
from .constants import (
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, ERROR_API_KEY, ERROR_GEMINI_FAILURE,
    HF_MODEL, HF_PROVIDER, HF_MAX_TOKENS, HF_TEMPERATURE, HF_TOP_P
)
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


class HFClient:
    """Client for interacting with Hugging Face models."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Hugging Face client.

        Args:
            api_key: Hugging Face API key (if None, reads from environment)
        """
        self.api_key = api_key or os.getenv('HF_TOKEN')
        
        if not self.api_key:
            raise ValueError(ERROR_API_KEY)

        self.model_name = os.getenv('HF_MODEL', HF_MODEL)
        self.provider = os.getenv('HF_PROVIDER', HF_PROVIDER)
        self.max_tokens = int(os.getenv('HF_MAX_TOKENS', str(HF_MAX_TOKENS)))
        self.temperature = float(os.getenv('HF_TEMPERATURE', str(HF_TEMPERATURE)))
        self.top_p = float(os.getenv('HF_TOP_P', str(HF_TOP_P)))

        os.environ['HF_TOKEN'] = self.api_key
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                token=self.api_key,
                trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                token=self.api_key,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            if not torch.cuda.is_available():
                self.model = self.model.to('cpu')
        except Exception as e:
            raise Exception(f"Failed to load Hugging Face model: {str(e)}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def generate_response(self, prompt: str) -> str:
        """
        Generate response from Hugging Face model with retry logic.

        Args:
            prompt: Input prompt for the model

        Returns:
            Generated response text

        Raises:
            Exception: If generation fails after retries
        """
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
            
            if torch.cuda.is_available():
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if response:
                return response.strip()
            else:
                return "No response generated"

        except Exception as e:
            raise Exception(f"Hugging Face generation failed: {str(e)}")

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
