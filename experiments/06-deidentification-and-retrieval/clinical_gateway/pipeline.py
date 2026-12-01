"""Sanitize locally before evidence selection; empty evidence never restores raw PHI."""
import time


class ClinicalPipeline:
    def __init__(self, privacy, selector):
        self.privacy = privacy
        self.selector = selector

    def process(self, note, question, task, token_budget=256, profile=None):
        start = time.perf_counter()
        sanitized_note = self.privacy.redact(note, profile).text
        sanitized_question = self.privacy.redact(question, profile).text
        selected = self.selector.select(sanitized_note, sanitized_question, task, token_budget)
        return {"context": selected.text, "sanitized_question": sanitized_question,
                "status": "ready_for_local_inference" if selected.text else "abstain_empty_selection",
                "privacy_method": self.privacy.name, "selection_method": self.selector.name,
                "preprocessing_ms": (time.perf_counter() - start) * 1000,
                "selection": selected,
                "external_route_approved": False}
