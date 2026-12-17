"""Domain exceptions."""


class SarathiError(Exception):
    """Base error for the platform."""


class ConfigurationError(SarathiError):
    pass


class LLMProviderError(SarathiError):
    """Raised when an LLM provider call fails (after retries)."""

    def __init__(self, provider: str, message: str, retryable: bool = True):
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.retryable = retryable


class AllProvidersFailedError(SarathiError):
    pass


class IntegrationError(SarathiError):
    """Raised when a PCMC backend system call fails."""


class GuardrailViolation(SarathiError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
