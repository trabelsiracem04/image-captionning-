class CaptioningError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidImageError(CaptioningError):
    status_code = 400
    code = "invalid_image"


class ImageTooLargeError(CaptioningError):
    status_code = 413
    code = "image_too_large"


class ModelUnavailableError(CaptioningError):
    status_code = 503
    code = "model_unavailable"
