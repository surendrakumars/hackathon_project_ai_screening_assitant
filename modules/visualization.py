"""
Visualization module for creating charts and analytics.
Uses Plotly for generating interactive charts.
"""

from typing import List, Dict, Any
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from .constants import CHART_COLORS


class Visualizer:
    """Visualizer for creating charts and analytics."""

    def __init__(self):
        """Initialize the visualizer."""
        self.colors = CHART_COLORS

    def create_bar_chart(self, candidates: List[Dict[str, Any]], 
                         title: str = "Candidate Scores") -> go.Figure:
        """
        Create bar chart for candidate scores.

        Args:
            candidates: List of candidate data with scores
            title: Chart title

        Returns:
            Plotly bar chart figure
        """
        names = [c.get('name', 'Unknown')[:15] for c in candidates]
        scores = [c.get('overall_score', 0) for c in candidates]

        fig = go.Figure(data=[
            go.Bar(x=names, y=scores, marker_color=self.colors[0])
        ])

        fig.update_layout(
            title=title,
            xaxis_title="Candidate",
            yaxis_title="Score",
            hovermode='x unified'
        )

        return fig

    def create_pie_chart_skills(self, skill_data: Dict[str, int],
                                 title: str = "Skills Distribution") -> go.Figure:
        """
        Create pie chart for skills distribution.

        Args:
            skill_data: Dictionary with skill names and counts
            title: Chart title

        Returns:
            Plotly pie chart figure
        """
        labels = list(skill_data.keys())
        values = list(skill_data.values())

        fig = go.Figure(data=[
            go.Pie(labels=labels, values=values, hole=0.3)
        ])

        fig.update_layout(title=title)
        return fig

    def create_radar_chart(self, candidate: Dict[str, Any],
                           title: str = "Skill Match Analysis") -> go.Figure:
        """
        Create radar chart for skill match analysis.

        Args:
            candidate: Candidate data with scores
            title: Chart title

        Returns:
            Plotly radar chart figure
        """
        categories = ['Semantic', 'Skill Match', 'Experience', 'Education']
        values = [
            candidate.get('semantic_score', 0),
            candidate.get('skill_match_score', 0),
            candidate.get('experience_score', 0),
            candidate.get('education_score', 0)
        ]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=candidate.get('name', 'Candidate'),
            line_color=self.colors[0]
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title=title
        )

        return fig

    def create_histogram(self, candidates: List[Dict[str, Any]],
                         title: str = "Score Distribution") -> go.Figure:
        """
        Create histogram for score distribution.

        Args:
            candidates: List of candidate data with scores
            title: Chart title

        Returns:
            Plotly histogram figure
        """
        scores = [c.get('overall_score', 0) for c in candidates]

        fig = go.Figure(data=[
            go.Histogram(x=scores, nbinsx=10, marker_color=self.colors[1])
        ])

        fig.update_layout(
            title=title,
            xaxis_title="Score",
            yaxis_title="Count"
        )

        return fig

    def create_fit_distribution_pie(self, candidates: List[Dict[str, Any]],
                                     title: str = "Fit Category Distribution") -> go.Figure:
        """
        Create pie chart for fit category distribution.

        Args:
            candidates: List of candidate data
            title: Chart title

        Returns:
            Plotly pie chart figure
        """
        fit_counts = {}
        for candidate in candidates:
            fit = candidate.get('fit_category', 'Unknown')
            fit_counts[fit] = fit_counts.get(fit, 0) + 1

        fig = go.Figure(data=[
            go.Pie(
                labels=list(fit_counts.keys()),
                values=list(fit_counts.values()),
                marker=dict(colors=[self.colors[0], self.colors[1], self.colors[2]])
            )
        ])

        fig.update_layout(title=title)
        return fig

    def create_score_comparison_chart(self, candidates: List[Dict[str, Any]],
                                       title: str = "Score Components Comparison") -> go.Figure:
        """
        Create grouped bar chart comparing score components.

        Args:
            candidates: List of candidate data
            title: Chart title

        Returns:
            Plotly grouped bar chart figure
        """
        names = [c.get('name', 'Unknown')[:15] for c in candidates[:10]]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name='Semantic',
            x=names,
            y=[c.get('semantic_score', 0) for c in candidates[:10]],
            marker_color=self.colors[0]
        ))

        fig.add_trace(go.Bar(
            name='Skill Match',
            x=names,
            y=[c.get('skill_match_score', 0) for c in candidates[:10]],
            marker_color=self.colors[1]
        ))

        fig.add_trace(go.Bar(
            name='Experience',
            x=names,
            y=[c.get('experience_score', 0) for c in candidates[:10]],
            marker_color=self.colors[2]
        ))

        fig.add_trace(go.Bar(
            name='Education',
            x=names,
            y=[c.get('education_score', 0) for c in candidates[:10]],
            marker_color=self.colors[3]
        ))

        fig.update_layout(
            title=title,
            barmode='group',
            xaxis_title="Candidate",
            yaxis_title="Score"
        )

        return fig

    def create_skill_gap_chart(self, matched: List[str], missing: List[str],
                                title: str = "Skill Gap Analysis") -> go.Figure:
        """
        Create bar chart showing skill gap.

        Args:
            matched: List of matched skills
            missing: List of missing skills
            title: Chart title

        Returns:
            Plotly bar chart figure
        """
        fig = go.Figure(data=[
            go.Bar(name='Matched Skills', x=['Matched'], y=[len(matched)], 
                   marker_color=self.colors[2]),
            go.Bar(name='Missing Skills', x=['Missing'], y=[len(missing)], 
                   marker_color=self.colors[3])
        ])

        fig.update_layout(
            title=title,
            barmode='group',
            yaxis_title="Count"
        )

        return fig

    def create_dashboard_metrics(self, stats: Dict[str, Any]) -> Dict[str, go.Figure]:
        """
        Create all dashboard charts.

        Args:
            stats: Summary statistics dictionary

        Returns:
            Dictionary with all chart figures
        """
        return {
            'fit_distribution': self.create_fit_distribution_pie(
                [], "Fit Category Distribution"
            )
        }

    def create_top_candidates_chart(self, candidates: List[Dict[str, Any]],
                                      top_n: int = 5) -> go.Figure:
        """
        Create chart for top N candidates.

        Args:
            candidates: List of candidate data
            top_n: Number of top candidates to show

        Returns:
            Plotly bar chart figure
        """
        sorted_candidates = sorted(
            candidates,
            key=lambda x: x.get('overall_score', 0),
            reverse=True
        )[:top_n]

        names = [c.get('name', 'Unknown')[:15] for c in sorted_candidates]
        scores = [c.get('overall_score', 0) for c in sorted_candidates]

        fig = go.Figure(data=[
            go.Bar(
                x=scores,
                y=names,
                orientation='h',
                marker=dict(color=scores, colorscale='Viridis')
            )
        ])

        fig.update_layout(
            title=f"Top {top_n} Candidates",
            xaxis_title="Overall Score",
            yaxis_title="Candidate"
        )

        return fig
