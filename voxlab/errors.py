class AppError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, *, details=None):
        self.code, self.message, self.status = code, message, status
        self.details = details
        super().__init__(message)
