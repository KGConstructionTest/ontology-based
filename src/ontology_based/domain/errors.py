"""Errors for invalid model replies in the MCP grounding phase."""


class GroundingResponseError(RuntimeError):
    def __init__(self, message: str, response: str) -> None:
        super().__init__(message)
        self.response = response


class GroundingValidationError(RuntimeError):
    def __init__(self, attempts: int, last_error: str) -> None:
        super().__init__("Wikidata grounding failed.")
        self.attempts = attempts
        self.last_error = last_error


class MCPToolArgumentsError(ValueError):
    """A model-requested action failed the discovered tool's argument schema."""
