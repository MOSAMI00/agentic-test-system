"""
Formal protocol defining isolated ephemeral container sandboxes.
Stage 3 Section 4.4.2.2 Listing 4.2.
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SandboxError(Exception):
    """Base exception for sandbox infrastructure errors."""
    pass


class SandboxInitializationError(SandboxError):
    """Raised when environment or container provisioning fails."""
    pass


class SandboxExecutionError(SandboxError):
    """Raised when command execution fails due to container or infrastructure error."""
    pass


class SandboxConfig(BaseModel):
    """
    Sandbox confinement and mounting configuration.
    Stage 3 Section 4.4.2.2 Listing 4.2.
    """
    model_config = ConfigDict(frozen=True)

    image_tag: str = "agentic-runner:0.1.0"
    timeout_sec: float = 30.0
    memory_limit: str = "512m"
    cpu_quota: float = 1.0
    pids_limit: int = 100
    network_disabled: bool = True
    read_only_mounts: Dict[Path, str] = Field(default_factory=dict)
    read_write_mounts: Dict[Path, str] = Field(default_factory=dict)
    environment_vars: Dict[str, str] = Field(default_factory=dict)

    @field_validator("timeout_sec", "cpu_quota", mode="before")
    @classmethod
    def _validate_positive_finite_float(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Expected a finite positive int or float (not bool or str), got {type(value).__name__}: {value!r}")
        num = float(value)
        if not math.isfinite(num) or num <= 0:
            raise ValueError(f"Value must be finite and > 0, got {value!r}")
        return num

    @field_validator("pids_limit", mode="before")
    @classmethod
    def _validate_pids_limit(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"pids_limit must be an int (not bool or str), got {type(value).__name__}: {value!r}")
        if value < 1:
            raise ValueError(f"pids_limit must be >= 1, got {value!r}")
        return value

    @field_validator("image_tag", "memory_limit", mode="before")
    @classmethod
    def _validate_non_empty_str(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a non-empty string, got {value!r}")
        return value


class ExecutionRawResult(BaseModel):
    """
    Low-level process execution outcomes and captured telemetry.
    Stage 3 Section 4.4.2.2 Listing 4.2.
    """
    model_config = ConfigDict(frozen=True)

    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool
    oom_killed: bool


@runtime_checkable
class SandboxManager(Protocol):
    """
    Formal protocol managing isolated ephemeral container sandboxes.
    Enforces security confinement, network disallowance, and resource boundaries.
    Stage 3 Section 4.4.2.2 Listing 4.2.
    """

    def create_environment(self, config: SandboxConfig) -> str:
        """
        Provisions an isolated container sandbox adhering strictly to SandboxConfig.

        :param config: Sandbox confinement and mounting configuration.
        :return: Unique container identifier string.
        :raises SandboxInitializationError: If daemon fails to spawn container.
        """
        ...

    def execute_command(
        self,
        container_id: str,
        command: List[str],
        workdir: str = "/workspace",
    ) -> ExecutionRawResult:
        """
        Executes a command inside the container under enforced timeout limits.

        :param container_id: Active container identifier.
        :param command: Command tokens (e.g., ['pytest', 'tests/']).
        :param workdir: Execution directory within container.
        :return: ExecutionRawResult containing exit codes and captured telemetry.
        """
        ...

    def cleanup(self, container_id: str) -> None:
        """
        Forcibly destroys and removes the container and associated ephemeral mounts.

        :param container_id: Identifier of container to terminate.
        """
        ...
