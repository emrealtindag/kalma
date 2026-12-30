"""kalma core exception hierarchy."""


class KalmaError(Exception):
    """base exception for kalma errors."""


class DimensionError(KalmaError):
    """raised when an array, vector, or matrix has an invalid shape."""


class NumericalError(KalmaError):
    """raised on non-finite values, invalid domains, or violated constraints."""


class ConvergenceError(KalmaError):
    """raised when an iterative algorithm fails to converge."""


class FrameError(KalmaError):
    """raised on invalid or disconnected coordinate frame operations."""
