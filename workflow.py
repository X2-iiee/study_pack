import json
import time
import logging
from typing import Callable, Optional, Type, TypeVar, List, Dict
from pydantic import BaseModel, Field
from groq import Groq, RateLimitError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ==========================================
# 1. Data Schemas & Shared Workflow Context
# ==========================================

class ModulePlan(BaseModel):
    module_title: str = Field(description="Title of the sub-topic or module")
    learning_objectives: List[str] = Field(description="2-3 specific learning goals")
    estimated_minutes: int = Field(description="Estimated study duration in minutes")


class StudyPlan(BaseModel):
    topic: str
    target_audience: str
    prerequisites: List[str]
    modules: List[ModulePlan]


class ModuleContent(BaseModel):
    module_title: str
    core_explanation: str = Field(description="Clear, structured explanation tailored to learner level")
    real_world_analogy: str = Field(description="Relatable analogy to cement understanding")
    worked_example: str = Field(description="Step-by-step practical example or code snippet")
    key_takeaways: List[str]


class GeneratedContent(BaseModel):
    sections: List[ModuleContent]


class QuizQuestion(BaseModel):
    question: str
    options: List[str] = Field(description="4 multiple-choice options")
    correct_answer: str = Field(description="Must match one of the options exactly")
    explanation: str = Field(description="Why the correct answer is right and others are wrong")


class AssessmentPack(BaseModel):
    questions: List[QuizQuestion]
    practical_exercise: str = Field(description="One hands-on prompt or mini-project for self-practice")


class ReviewReport(BaseModel):
    quality_score: int = Field(description="Score from 1 to 10 evaluating accuracy and alignment")
    strengths: List[str]
    identified_gaps_or_errors: List[str] = Field(description="Factual issues, missing objectives, or unclear explanations")
    refinement_instructions: List[str] = Field(description="Actionable edits for the refinement stage")


class FinalStudyPack(BaseModel):
    title: str
    executive_summary: str
    refined_sections: List[ModuleContent]
    final_assessment: AssessmentPack
    study_tips: List[str]


class WorkflowContext(BaseModel):
    """Shared state passed across all 5 workflow stages."""
    topic: str
    level: str
    goal: str
    plan: Optional[StudyPlan] = None
    content: Optional[GeneratedContent] = None
    assessment: Optional[AssessmentPack] = None
    review: Optional[ReviewReport] = None
    final_pack: Optional[FinalStudyPack] = None
    logs: List[str] = Field(default_factory=list)
    errors: Dict[str, str] = Field(default_factory=dict)


# ==========================================
# 2. Multi-Stage AI Workflow Engine (Groq Free Tier)
# ==========================================

class WorkflowStageError(Exception):
    """Custom exception raised when an AI workflow stage fails after retries."""
    pass


class StudyPackWorkflow:
    def __init__(self, api_key: str, model_id: str = "openai/gpt-oss-120b", max_retries: int = 3):
        self.client = Groq(api_key=api_key.strip())
        self.model_id = model_id
        self.max_retries = max_retries

    def _call_structured_llm(
        self,
        stage_name: str,
        system_instruction: str,
        prompt: str,
        response_schema: Type[T],
    ) -> T:
        """Executes a Groq LLM call with Pydantic JSON validation and rate-limit handling."""
        schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
        enforced_system_prompt = (
            f"{system_instruction}\n\n"
            "CRITICAL OUTPUT RULES:\n"
            "1. Output ONLY a single valid JSON object matching the schema below.\n"
            "2. Do NOT wrap output in markdown ```json blocks or include extra commentary.\n"
            "3. Keep explanations concise and high-signal so the entire JSON fits cleanly.\n"
            f"JSON Schema:\n{schema_json}"
        )

        last_error = None
        for attempt in range(1, self.max_retries + 2):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": enforced_system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.3,
                    max_tokens=4096,
                )
                raw_json = completion.choices[0].message.content
                if not raw_json:
                    raise ValueError(f"Empty response received from Groq for '{stage_name}'.")
                return response_schema.model_validate_json(raw_json)

            except RateLimitError as e:
                last_error = e
                wait_seconds = 12 * attempt
                logger.warning(f"[{stage_name}] Groq free-tier rate limit hit. Waiting {wait_seconds}s...")
                if attempt <= self.max_retries:
                    time.sleep(wait_seconds)
            except Exception as e:
                last_error = e
                logger.warning(f"[{stage_name}] Attempt {attempt} failed: {e}")
                if attempt <= self.max_retries:
                    time.sleep(2 * attempt)

        raise WorkflowStageError(
            f"Stage '{stage_name}' failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def stage_1_planning(self, ctx: WorkflowContext) -> WorkflowContext:
        ctx.logs.append("Stage 1 (Planning): Designing personalized curriculum outline...")
        system_prompt = (
            "You are an expert curriculum architect. Break down the user's topic into 3 logical, "
            "progressive learning modules tailored strictly to their proficiency level and goal."
        )
        user_prompt = (
            f"Topic: {ctx.topic}\n"
            f"Learner Proficiency Level: {ctx.level}\n"
            f"Learning Goal: {ctx.goal}\n"
            "Create a structured 3-module study plan."
        )
        ctx.plan = self._call_structured_llm("Planning", system_prompt, user_prompt, StudyPlan)
        ctx.logs.append(f"Stage 1 Complete: Created {len(ctx.plan.modules)} modules.")
        return ctx

    def stage_2_content_generation(self, ctx: WorkflowContext) -> WorkflowContext:
        if not ctx.plan:
            raise WorkflowStageError("Cannot run Content Generation without a valid StudyPlan.")

        ctx.logs.append("Stage 2 (Content Generation): Drafting lessons, analogies, and worked examples...")
        system_prompt = (
            "You are a master educator. Generate clear, concise, engaging instructional content for each "
            "module in the provided plan. Match the tone and depth to the learner's proficiency level."
        )
        user_prompt = (
            f"Learner Level: {ctx.level} | Goal: {ctx.goal}\n"
            f"Approved Study Plan:\n{ctx.plan.model_dump_json()}\n\n"
            "Generate educational content for every module in this plan."
        )
        ctx.content = self._call_structured_llm(
            "Content Generation", system_prompt, user_prompt, GeneratedContent
        )
        ctx.logs.append(f"Stage 2 Complete: Generated content for {len(ctx.content.sections)} sections.")
        return ctx

    def stage_3_assessment(self, ctx: WorkflowContext) -> WorkflowContext:
        if not ctx.content:
            raise WorkflowStageError("Cannot run Assessment without GeneratedContent.")

        ctx.logs.append("Stage 3 (Assessment): Building diagnostic MCQs and hands-on exercise...")
        system_prompt = (
            "You are an assessment specialist. Create 3 multiple-choice questions and 1 practical "
            "exercise directly testing the concepts taught in the generated study content."
        )
        user_prompt = (
            f"Topic: {ctx.topic} ({ctx.level})\n"
            f"Study Content:\n{ctx.content.model_dump_json()}\n\n"
            "Create an assessment pack aligned strictly to this material."
        )
        ctx.assessment = self._call_structured_llm(
            "Assessment", system_prompt, user_prompt, AssessmentPack
        )
        ctx.logs.append(f"Stage 3 Complete: Created {len(ctx.assessment.questions)} MCQs + 1 exercise.")
        return ctx

    def stage_4_review(self, ctx: WorkflowContext) -> WorkflowContext:
        if not ctx.plan or not ctx.content or not ctx.assessment:
            raise WorkflowStageError("Cannot run Review without Plan, Content, and Assessment.")

        ctx.logs.append("Stage 4 (Review): Auditing pedagogical alignment, accuracy, and clarity...")
        system_prompt = (
            "You are an academic quality reviewer. Audit the study plan, lesson content, and quiz "
            "questions for factual accuracy, alignment with the learner's level, and clarity."
        )
        user_prompt = (
            f"Target Level: {ctx.level} | Goal: {ctx.goal}\n"
            f"Plan: {ctx.plan.model_dump_json()}\n"
            f"Content: {ctx.content.model_dump_json()}\n"
            f"Assessment: {ctx.assessment.model_dump_json()}\n\n"
            "Provide an honest quality score (1-10) and concise refinement instructions."
        )
        ctx.review = self._call_structured_llm("Review", system_prompt, user_prompt, ReviewReport)
        ctx.logs.append(f"Stage 4 Complete: Quality Score = {ctx.review.quality_score}/10.")
        return ctx

    def stage_5_refinement(self, ctx: WorkflowContext) -> WorkflowContext:
        if not ctx.content or not ctx.assessment or not ctx.review:
            raise WorkflowStageError("Cannot run Refinement without Content, Assessment, and Review.")

        ctx.logs.append("Stage 5 (Refinement): Applying reviewer feedback and polishing final pack...")
        system_prompt = (
            "You are a senior curriculum editor. Produce the final, publication-ready study pack by "
            "incorporating the fixes from the Review Report into the content and assessment."
        )
        user_prompt = (
            f"Topic: {ctx.topic} | Level: {ctx.level} | Goal: {ctx.goal}\n"
            f"Draft Content: {ctx.content.model_dump_json()}\n"
            f"Draft Assessment: {ctx.assessment.model_dump_json()}\n"
            f"Reviewer Audit: {ctx.review.model_dump_json()}\n\n"
            "Produce the polished FinalStudyPack."
        )
        ctx.final_pack = self._call_structured_llm(
            "Refinement", system_prompt, user_prompt, FinalStudyPack
        )
        ctx.logs.append("Stage 5 Complete: Final personalized study pack ready.")
        return ctx

    def run(
        self,
        topic: str,
        level: str,
        goal: str,
        on_stage_update: Optional[Callable[[int, str, WorkflowContext], None]] = None,
    ) -> WorkflowContext:
        """Orchestrates the 5 stages sequentially with context passing and error capture."""
        ctx = WorkflowContext(topic=topic, level=level, goal=goal)
        stages = [
            (1, "Planning", self.stage_1_planning),
            (2, "Content Generation", self.stage_2_content_generation),
            (3, "Assessment", self.stage_3_assessment),
            (4, "Review", self.stage_4_review),
            (5, "Refinement", self.stage_5_refinement),
        ]

        for step_num, name, stage_fn in stages:
            try:
                if on_stage_update:
                    on_stage_update(step_num, f"Running Stage {step_num}/5: {name}...", ctx)
                ctx = stage_fn(ctx)
                # Brief pause between stages to respect Groq's 8,000 TPM free-tier bucket
                if step_num < 5:
                    time.sleep(2.5)
            except Exception as e:
                error_msg = str(e)
                ctx.errors[name] = error_msg
                ctx.logs.append(f"ERROR in Stage {step_num} ({name}): {error_msg}")
                logger.error(f"Workflow halted at {name}: {error_msg}")
                break

        return ctx
