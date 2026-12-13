"""Opt-in benchmark prompt, also checked by the offline verifier."""

PIN = """
This desk supports source references in the working note. For a one-time file, immediately call zap with {"note":"@pin latest"} after the read. The note then points to that tool result. A bulk release keeps the referenced pair until you replace the note. Each new pin replaces the old one. Use the retained source for follow-ups. Reopen ordinary files as needed."""
