"""Remote Hugging Face inference client.

This module deliberately uses the hosted Hugging Face inference API rather than
loading an 8B model (and PyTorch) on the local machine.
"""

import json
import os
import ssl
from typing import Dict, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .constants import ERROR_API_KEY, HF_MAX_TOKENS, HF_MODEL, HF_PROVIDER, HF_TEMPERATURE, HF_TOP_P
from .prompts import RECRUITER_PROMPT, SUMMARY_PROMPT, HIRING_BRIEF_PROMPT


class HFClient:
    """Client for Hugging Face's OpenAI-compatible hosted inference endpoint."""

    endpoint = "https://router.huggingface.co/v1/chat/completions"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("HF_TOKEN")
        if not self.api_key:
            raise ValueError("HF_TOKEN is not configured. Add it to .env.")

        self.model_name = os.getenv("HF_MODEL", HF_MODEL)
        self.provider = os.getenv("HF_PROVIDER", HF_PROVIDER)
        self.max_tokens = int(os.getenv("HF_MAX_TOKENS", str(HF_MAX_TOKENS)))
        self.temperature = float(os.getenv("HF_TEMPERATURE", str(HF_TEMPERATURE)))
        self.top_p = float(os.getenv("HF_TOP_P", str(HF_TOP_P)))

    def generate_response(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        # The router accepts automatic provider selection; omit it when unset.
        if self.provider and self.provider.lower() != "auto":
            payload["provider"] = self.provider

        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        context = ssl._create_unverified_context() if os.getenv("DISABLE_SSL_VERIFICATION") == "1" else None
        try:
            with urlopen(request, timeout=120, context=context) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Hugging Face API returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Could not reach Hugging Face API: {error.reason}") from error

        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as error:
            raise RuntimeError(f"Unexpected Hugging Face response: {result}") from error

    def analyze_candidate(self, resume_text: str, job_description: str) -> Dict[str, str]:
        response = self.generate_response(RECRUITER_PROMPT.format(
            resume_text=resume_text, job_description=job_description
        ))
        return self._parse_analysis_response(response)

    def generate_summary(self, candidate_data: Dict, job_description: str) -> str:
        return self.generate_response(SUMMARY_PROMPT.format(
            name=candidate_data.get("name", "Candidate"),
            skills=candidate_data.get("skills", "Not specified"),
            experience=candidate_data.get("experience", "Not specified"),
            overall_score=candidate_data.get("overall_score", 0),
            job_description=job_description,
        ))

    def generate_hiring_brief(self, candidate_data: Dict, job_description: str) -> str:
        return self.generate_response(HIRING_BRIEF_PROMPT.format(
            candidate_data=json.dumps(candidate_data, indent=2, default=str),
            job_description=job_description,
        ))

    @staticmethod
    def _parse_analysis_response(response: str) -> Dict[str, str]:
        sections = {key: "Not specified" for key in (
            "strengths", "weaknesses", "missing_skills", "recommendation", "interview_questions"
        )}
        labels = {
            "strength": "strengths", "weakness": "weaknesses", "missing skill": "missing_skills",
            "recommendation": "recommendation", "interview question": "interview_questions",
        }
        current = None
        content = []
        for raw_line in response.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            matched = next((section for label, section in labels.items() if label in line.lower() and ":" in line), None)
            if matched:
                if current:
                    sections[current] = "\n".join(content).strip() or "Not specified"
                current, content = matched, [line.split(":", 1)[1].strip()]
            elif current:
                content.append(line)
        if current:
            sections[current] = "\n".join(content).strip() or "Not specified"
        return sections
