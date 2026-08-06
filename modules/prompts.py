"""
Prompts module for LLM interactions.
Contains prompt templates for candidate analysis and summary generation.
"""

RECRUITER_PROMPT = """
You are an experienced HR recruiter. Analyze the following candidate resume against the job description.

CANDIDATE RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide a concise analysis with the following sections:

1. Strengths: What are the candidate's key strengths and qualifications?

2. Weaknesses: What are the candidate's potential weaknesses or gaps?

3. Missing Skills: What important skills from the job description are missing in the resume?

4. Hiring Recommendation: Should we hire this candidate? (Strongly Recommend / Recommend / Consider / Do Not Recommend) with a brief justification.

5. Interview Questions: Generate 3-5 specific interview questions to assess this candidate's fit for the role.

Keep each section concise and to the point. Never invent information that is not present in the resume. If information is not available, write "Not Found".
"""

SUMMARY_PROMPT = """
You are an expert technical recruiter. Write a professional summary for this candidate in maximum 120 words.

CANDIDATE DETAILS:
- Name: {name}
- Skills: {skills}
- Experience: {experience}
- Overall Match Score: {overall_score}%

JOB DESCRIPTION:
{job_description}

The summary should highlight:
- Key qualifications and experience
- Skill alignment with the role
- Overall fit assessment
- Hiring recommendation

Keep it professional, concise, and actionable for hiring managers.
"""

INTERVIEW_QUESTIONS_PROMPT = """
Generate targeted interview questions for a candidate based on their resume and the job requirements.

CANDIDATE RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Generate 5 interview questions that assess:
1. Technical competency
2. Problem-solving skills
3. Experience relevance
4. Cultural fit
5. Growth potential

Each question should be specific and actionable.
"""

SKILL_GAP_ANALYSIS_PROMPT = """
Analyze the skill gap between the candidate's skills and the job requirements.

CANDIDITE SKILLS:
{candidate_skills}

REQUIRED SKILLS:
{required_skills}

Provide:
1. Matched skills (candidate has these)
2. Missing skills (candidate lacks these)
3. Additional skills (candidate has extra skills not required)
4. Overall skill gap percentage

Be specific and concise.
"""

ATS_SCORE_EXPLANATION_PROMPT = """
Explain the ATS (Applicant Tracking System) score for this candidate.

CANDIDATE SCORES:
- Semantic Similarity: {semantic_score}%
- Skill Match: {skill_match_score}%
- Experience Score: {experience_score}%
- Education Score: {education_score}%
- Overall Score: {overall_score}%

Explain what each score means and how it contributes to the overall assessment. Keep it clear and actionable for recruiters.
"""

RECRUITER_NOTES_PROMPT = """
Generate professional recruiter notes for this candidate to share with the hiring team.

CANDIDATE INFORMATION:
{candidate_data}

JOB DESCRIPTION:
{job_description}

Include:
- Quick summary of qualifications
- Key strengths
- Potential concerns
- Recommended next steps
- Overall recommendation

Keep it professional and suitable for internal team communication.
"""

HIRING_BRIEF_PROMPT = """
You are preparing a slide-ready hiring brief for a hackathon demo.
Your job is to turn the candidate profile into a memorable, evidence-backed decision aid.

CANDIDATE INFORMATION:
{candidate_data}

JOB DESCRIPTION:
{job_description}

Write the brief with these sections exactly:
1. Verdict: one short line choosing one of these labels only: Hire Now, Train Fast, or Pass.
2. Why It Stands Out: 2-3 bullet points focused on the strongest evidence.
3. Main Risk: 1-2 bullet points describing the biggest gap or uncertainty.
4. 30/60/90-Day Plan: practical ramp-up steps for the first three months.
5. Interview Focus: 3 specific questions to validate the most important risk or skill gap.
6. PPT Takeaway: one punchy sentence that a presenter can read aloud in under 12 seconds.

Keep it concise, concrete, and grounded in the resume data. Do not invent facts.
"""
