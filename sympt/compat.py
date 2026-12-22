"""Old spellings of renamed names, kept for now so that existing code keeps working."""

import warnings


def warn_renamed(old: str, new: str) -> None:
    """
    Warns (``FutureWarning``) that ``old`` is the old spelling of ``new``.

    Parameters
    ----------
    old : str
        The old spelling, as the caller used it.
    new : str
        The new spelling to use instead.
    """
    # stacklevel 3: the warning points at the user's code, past the wrapper that calls this
    warnings.warn(
        f"`{old}` is renamed to `{new}`; the old spelling will be removed in a future version of SymPT.",
        FutureWarning,
        stacklevel=3,
    )
