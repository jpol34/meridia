class SandboxViolation(RuntimeError):
    """Raised inside the sandbox worker process when candidate code calls a neutered
    dangerous function (os.system, subprocess.*, open, etc.) regardless of how it reached
    the underlying module object."""
