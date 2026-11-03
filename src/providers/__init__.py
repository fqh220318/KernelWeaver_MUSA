"""Provider exports for the STARK-style workflow."""

from .base_provider import AgentProvider
from .claude_provider import ClaudeCompatibleConfig, ClaudeCompatibleProvider
from .mock_provider import MockProvider
from .openai_provider import OpenAICompatibleConfig, OpenAICompatibleProvider
from .cudallm_provider import LocalCudaLLMConfig, LocalCudaLLMProvider
from .prompt_guidance import (
    GUIDANCE_PROMPT_ROLES,
    clear_prompt_guidance,
    guidance_suffix,
    prompt_guidance_state,
    set_prompt_guidance,
)
from .role_router import RoleRoutedProvider

__all__ = [
    'AgentProvider',
    'ClaudeCompatibleConfig',
    'ClaudeCompatibleProvider',
    'GUIDANCE_PROMPT_ROLES',
    'LocalCudaLLMConfig',
    'LocalCudaLLMProvider',
    'MockProvider',
    'OpenAICompatibleConfig',
    'OpenAICompatibleProvider',
    'RoleRoutedProvider',
    'clear_prompt_guidance',
    'guidance_suffix',
    'prompt_guidance_state',
    'set_prompt_guidance',
]
