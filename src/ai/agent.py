"""
Autonomous AI Data Scientist Agent
Coordinates data understanding, model interpretation, and natural language chat queries.
"""

from typing import Dict, Any, List, Optional
from src.ai.llm_client import LLMClient
from src.ai.prompts import AI_DATA_SCIENTIST_SYSTEM_PROMPT, CHAT_QUERY_PROMPT, EXECUTIVE_SUMMARY_PROMPT
from src.ai.insights import InsightsEngine
from src.utils.logger import logger

class AIDataScientistAgent:
    """Orchestrates AI analysis and natural language conversation."""
    
    def __init__(self, provider: str = "auto", api_key: Optional[str] = None):
        self.llm_client = LLMClient(provider=provider, api_key=api_key)
        self.chat_history: List[Dict[str, str]] = []

    def answer_query(self, user_query: str, pipeline_context: Dict[str, Any]) -> str:
        """Process user's natural language question about the dataset/models."""
        logger.info(f"Agent received user query: '{user_query}'")
        
        # Build prompt context
        ctx = pipeline_context
        dataset_name = ctx.get("dataset_name", "Uploaded Dataset")
        total_rows = ctx.get("total_rows", "N/A")
        total_cols = ctx.get("total_cols", "N/A")
        target_col = ctx.get("target_col", "N/A")
        problem_type = ctx.get("problem_type", "N/A")
        best_model_name = ctx.get("best_model_name", "N/A")
        best_metric = ctx.get("best_metric", "N/A")
        top_features = ctx.get("top_features", [])
        
        top_feat_str = ", ".join(top_features[:5]) if top_features else "None"
        key_findings = "; ".join(ctx.get("eda_insights", [])[:3])
        
        system_prompt = AI_DATA_SCIENTIST_SYSTEM_PROMPT
        user_prompt = CHAT_QUERY_PROMPT.format(
            dataset_name=dataset_name,
            total_rows=total_rows,
            total_cols=total_cols,
            target_col=target_col,
            problem_type=problem_type,
            best_model_name=best_model_name,
            best_metric_name="Metric",
            best_metric_val=best_metric,
            top_features=top_feat_str,
            key_findings=key_findings,
            user_query=user_query
        )
        
        response = self.llm_client.generate_response(system_prompt, user_prompt, context=ctx)
        
        # Record in history
        self.chat_history.append({"role": "user", "content": user_query})
        self.chat_history.append({"role": "assistant", "content": response})
        
        return response

    def generate_executive_summary(self, pipeline_context: Dict[str, Any]) -> str:
        """Generate comprehensive narrative executive report."""
        ctx = pipeline_context
        
        leaderboard_str = ctx.get("leaderboard_summary", "AutoML Leaderboard evaluated.")
        top_feat_str = ", ".join(ctx.get("top_features", []))
        
        user_prompt = EXECUTIVE_SUMMARY_PROMPT.format(
            total_rows=ctx.get("total_rows", 0),
            total_cols=ctx.get("total_cols", 0),
            target_col=ctx.get("target_col", "N/A"),
            problem_type=ctx.get("problem_type", "ML"),
            quality_score=ctx.get("quality_score", 100),
            missing_pct=ctx.get("missing_pct", 0),
            duplicate_rows=ctx.get("duplicate_rows", 0),
            leaderboard_summary=leaderboard_str,
            top_features=top_feat_str
        )
        
        return self.llm_client.generate_response(
            AI_DATA_SCIENTIST_SYSTEM_PROMPT, user_prompt, context=ctx
        )
