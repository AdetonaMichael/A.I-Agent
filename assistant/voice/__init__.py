class VoiceError(RuntimeError):
    """Base error for a voice-interface setup or runtime failure."""


class VoiceDependencyError(VoiceError):
    """A required optional voice dependency is missing."""


class VoiceDeviceError(VoiceError):
    """An audio input or output device could not be opened."""


class VoiceModelError(VoiceError):
    """A local speech model could not be located or loaded."""
