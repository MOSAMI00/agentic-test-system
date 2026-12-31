"""
Dependency injection service factory for the Agentic Test Generation System CLI.
Adheres strictly to Stage 3 Layer 1 Presentation Layer specifications and WBS 1.6.3C.

Constructs WorkflowEngine instances with SQLite persistence connections and swappable
domain service adapters, enabling pure mock execution during CLI testing without real
Docker or LLM providers.
"""

from pathlib import Path
from typing import Any, Callable, Optional, Union
import os
import sqlite3

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.config import settings
from agentic_test.core.models import FailureCategory, ProjectLayout
from agentic_test.core.protocols.sandbox import SandboxManager
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionService
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.validation.pipeline import ValidationPipeline
from agentic_test.workflow.engine import WorkflowEngine


class ConfigurationError(Exception):
    """Raised when runtime environment configuration, credentials, or live adapters are unavailable."""
    pass


def _default_mock_llm_factory(schema: Any) -> Any:
    if schema == CandidateSynthesisSchema:
        return CandidateSynthesisSchema(
            imports=(),
            test_code="def test_candidate_offline():\n    assert True\n",
            rationale="Offline deterministic synthesis for verification.",
            mock_targets=(),
        )
    if schema == DiagnosisResponseSchema:
        return DiagnosisResponseSchema(
            category=FailureCategory.UNKNOWN,
            confidence=0.75,
            explanation="Offline deterministic failure diagnosis.",
        )
    raise ValueError(f"Unsupported mock LLM response schema: {schema}")


EngineFactory = Callable[..., WorkflowEngine]

_custom_engine_factory: Optional[EngineFactory] = None


def set_engine_factory(factory: Optional[EngineFactory]) -> None:
    """Configures a custom factory for creating WorkflowEngine instances (used in tests)."""
    global _custom_engine_factory
    _custom_engine_factory = factory


def get_engine_factory() -> EngineFactory:
    """Returns the currently active engine factory."""
    return _custom_engine_factory or default_create_workflow_engine


def default_create_workflow_engine(
    db_path: Union[str, Path] = ".agentic_test.db",
    repo_path: Optional[Path] = None,
    *,
    offline: bool = False,
    model: Optional[str] = None,
    repository: Optional[SQLiteRepository] = None,
    event_store: Optional[SQLiteEventStore] = None,
    analysis_service: Optional[AnalysisService] = None,
    planner: Optional[ExecutionPlanner] = None,
    generation_service: Optional[GenerationService] = None,
    validation_pipeline: Optional[ValidationPipeline] = None,
    execution_service: Optional[ExecutionService] = None,
    diagnosis_service: Optional[DiagnosisService] = None,
    project_layout: Optional[ProjectLayout] = None,
    image_tag: Optional[str] = None,
) -> WorkflowEngine:
    """
    Constructs a WorkflowEngine with initialized SQLite repository and event store.
    Supports explicit offline mode (offline=True) using in-memory mock adapters
    and live mode (offline=False) failing closed with ConfigurationError if live
    adapters are unconfigured.
    """
    if repository is None or event_store is None:
        conn = init_database(db_path)
        if repository is None:
            repository = SQLiteRepository(conn)
        if event_store is None:
            event_store = SQLiteEventStore(conn)

    # Instantiate default domain analysis and planning services if not injected
    if analysis_service is None:
        analysis_service = AnalysisService()
    if planner is None:
        planner = ExecutionPlanner()

    if offline:
        # Offline mode: Use existing in-memory mock adapters without external API or Docker calls
        mock_llm = MockLLMService(default_factory=_default_mock_llm_factory)
        mock_sandbox = MockSandboxManager()

        if validation_pipeline is None:
            if repo_path is None:
                raise ConfigurationError(
                    "Offline mode requires repo_path when constructing ValidationPipeline "
                    "(needed for INV-02 source-tree verification, conftest.py mirroring, and overlap checks)."
                )
            validation_pipeline = ValidationPipeline(
                sandbox_manager=mock_sandbox,
                source_root=repo_path,
            )
        if generation_service is None:
            generation_service = GenerationService(
                llm_service=mock_llm,
                repo_root=repo_path,
            )
        if execution_service is None:
            if repo_path is None:
                raise ConfigurationError(
                    "Offline mode requires repo_path when constructing ExecutionService "
                    "(refusing to fall back to cwd for INV-02 source hashing)."
                )
            execution_service = ExecutionService(
                sandbox_manager=mock_sandbox,
                source_root=repo_path,
                timeout_sec=settings.default_timeout_sec,
                memory_limit=settings.memory_limit,
                cpu_quota=settings.cpu_quota,
                pids_limit=settings.pids_limit,
                project_layout=project_layout,
                image_tag=image_tag if image_tag is not None else "agentic-runner:0.1.0",
            )
        if diagnosis_service is None:
            diagnosis_service = DiagnosisService(
                llm_service=mock_llm,
            )
    else:
        # Live mode: Verify required live adapters or fail closed
        if generation_service is None:
            openai_key = (
                settings.openai_api_key.get_secret_value()
                if settings.openai_api_key is not None
                else os.environ.get("OPENAI_API_KEY")
            )
            gemini_key = (
                settings.gemini_api_key.get_secret_value()
                if settings.gemini_api_key is not None
                else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            )
            generic_key = os.environ.get("AGENTIC_TEST_API_KEY")
            anthropic_key = (
                settings.anthropic_api_key.get_secret_value()
                if settings.anthropic_api_key is not None
                else os.environ.get("ANTHROPIC_API_KEY")
            )
            openrouter_key = (
                settings.openrouter_api_key.get_secret_value()
                if settings.openrouter_api_key is not None
                else (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("AGENTIC_TEST_OPENROUTER_API_KEY"))
            )

            configured_model = (
                model
                or settings.llm_model
                or os.environ.get("AGENTIC_TEST_LLM_MODEL")
                or os.environ.get("LLM_MODEL")
            )

            if not configured_model:
                if openrouter_key and not (openai_key or gemini_key or anthropic_key):
                    configured_model = "openrouter/deepseek/deepseek-v4-flash"
                elif gemini_key and not openai_key:
                    configured_model = "openrouter/deepseek/deepseek-v4-flash"
                elif anthropic_key and not openai_key:
                    configured_model = "claude-3-5-sonnet-20241022"
                elif openai_key:
                    configured_model = "gpt-4o-mini"
                else:
                    configured_model = "openrouter/deepseek/deepseek-v4-flash"

            m = configured_model.lower()
            if m.startswith("openrouter/") or "openrouter" in m:
                selected_key = openrouter_key or generic_key
                checked_vars = "OPENROUTER_API_KEY, AGENTIC_TEST_OPENROUTER_API_KEY, AGENTIC_TEST_API_KEY"
                has_api_key = bool(selected_key)
            elif m.startswith("gemini/") or "gemini" in m:
                selected_key = gemini_key or generic_key
                checked_vars = "GEMINI_API_KEY, GOOGLE_API_KEY, AGENTIC_TEST_API_KEY"
                has_api_key = bool(selected_key)
            elif m.startswith("anthropic/") or "claude" in m:
                selected_key = anthropic_key or generic_key
                checked_vars = "ANTHROPIC_API_KEY, AGENTIC_TEST_API_KEY"
                has_api_key = bool(selected_key)
            else:
                selected_key = openai_key or generic_key
                checked_vars = "OPENAI_API_KEY, AGENTIC_TEST_API_KEY"
                has_api_key = bool(selected_key)

            if not has_api_key:
                msg = (
                    f"Live LLM service unavailable: API key not configured for model '{configured_model}'. "
                    f"Checked environment variables: {checked_vars}. "
                )
                if configured_model == "openrouter/deepseek/deepseek-v4-flash":
                    msg += (
                        "The default model requires OPENROUTER_API_KEY "
                        "(or AGENTIC_TEST_OPENROUTER_API_KEY / AGENTIC_TEST_API_KEY). "
                    )
                if gemini_key and not (openrouter_key or openai_key or anthropic_key or generic_key):
                    msg += "Note: GEMINI_API_KEY is the only provider key present. "
                msg += (
                    "Fix by either setting the required key or passing --model with a model whose provider key is set "
                    "(or run with --offline for local deterministic execution)."
                )
                raise ConfigurationError(msg)
            from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker

            shared_budget = RunBudgetTracker(max_requests=20)
            gen_llm = LiteLLMService(
                model=configured_model,
                api_key=selected_key,
                allow_external_transmission=True,
                budget_tracker=shared_budget,
                budget_purpose="generation",
            )
            generation_service = GenerationService(
                llm_service=gen_llm,
                repo_root=repo_path,
            )
            if diagnosis_service is None:
                diag_llm = LiteLLMService(
                    model=configured_model,
                    api_key=selected_key,
                    allow_external_transmission=True,
                    budget_tracker=shared_budget,
                    budget_purpose="diagnosis",
                )
                diagnosis_service = DiagnosisService(llm_service=diag_llm)

        docker_mgr: Optional[SandboxManager] = (
            execution_service._sandbox_manager if execution_service is not None else None
        )
        if docker_mgr is None and (execution_service is None or validation_pipeline is None):
            from agentic_test.execution.docker_sandbox import is_docker_sdk_available
            if not is_docker_sdk_available():
                raise ConfigurationError(
                    "Live Docker sandbox unavailable: The 'docker' Python package is not installed. "
                    "Install it or run with --offline for local deterministic execution."
                )
            from agentic_test.execution.docker_sandbox import DockerSandboxManager
            try:
                docker_mgr = DockerSandboxManager()
                docker_mgr._get_client().ping()
            except Exception as err:
                raise ConfigurationError(
                    f"Live Docker sandbox unavailable: Docker daemon is not reachable ({err}). "
                    "Ensure Docker is running or run with --offline for local deterministic execution."
                ) from err

        # Live mode: require repo_path whenever constructing ValidationPipeline or ExecutionService
        if (validation_pipeline is None or execution_service is None) and repo_path is None:
            raise ConfigurationError(
                "Live mode requires repo_path when constructing ValidationPipeline or ExecutionService "
                "(needed for INV-02 source-tree verification, conftest.py mirroring, and overlap checks)."
            )

        # Live mode: Always construct ValidationPipeline with containerized Gate 3 collection screening
        if validation_pipeline is None:
            validation_pipeline = ValidationPipeline(
                sandbox_manager=docker_mgr,
                source_root=repo_path,
            )

        if execution_service is None:
            if docker_mgr is None:
                raise ConfigurationError(
                    "Live Docker sandbox unavailable: DockerSandboxManager was not initialized."
                )
            assert repo_path is not None
            execution_service = ExecutionService(
                sandbox_manager=docker_mgr,
                source_root=repo_path,
                timeout_sec=settings.default_timeout_sec,
                memory_limit=settings.memory_limit,
                cpu_quota=settings.cpu_quota,
                pids_limit=settings.pids_limit,
                project_layout=project_layout,
                image_tag=image_tag if image_tag is not None else "agentic-runner:0.1.0",
            )

        if diagnosis_service is None:
            raise ConfigurationError(
                "Live diagnosis service unavailable: DiagnosisService requires a configured LLMService. "
                "Configure OPENAI_API_KEY or run with --offline for local deterministic execution."
            )

    return WorkflowEngine(
        repository=repository,
        event_store=event_store,
        analysis_service=analysis_service,
        planner=planner,
        generation_service=generation_service,
        validation_pipeline=validation_pipeline,
        execution_service=execution_service,
        diagnosis_service=diagnosis_service,
    )


def create_workflow_engine(
    db_path: Union[str, Path] = ".agentic_test.db",
    repo_path: Optional[Path] = None,
    offline: bool = False,
    **kwargs: object,
) -> WorkflowEngine:
    """Dispatches engine creation to the configured factory."""
    factory = get_engine_factory()
    return factory(db_path=db_path, repo_path=repo_path, offline=offline, **kwargs)
