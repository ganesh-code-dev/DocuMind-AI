"""Tests for concise, original-text answer extraction."""

from unittest import TestCase

from documind_ai.answer_extractor import extract_relevant_passage


CV_PASSAGE = (
    "SAMPLE PROFILE India | PHONE_PLACEHOLDER | "
    "EMAIL_PLACEHOLDER CAREER OBJECTIVE Motivated and detail-oriented "
    "B.Tech student with good English proficiency. EDUCATION Bachelor of "
    "Technology (B.Tech) Expected graduation: 2028 SVYASA Deemed to be "
    "University KEY SKILLS English reading and comprehension LANGUAGES English "
    "WORK AVAILABILITY Work preference: Remote"
)


class TestAnswerExtractor(TestCase):
    """Ensure extracts stay factual and focused on the query terms."""

    def test_expected_graduation_year_extracts_small_original_window(self) -> None:
        extract = extract_relevant_passage(
            CV_PASSAGE,
            "What is the candidate's expected graduation year?",
        )

        self.assertIn("Expected graduation: 2028", extract)
        self.assertNotIn("PHONE_PLACEHOLDER", extract)
        self.assertNotIn("EMAIL_PLACEHOLDER", extract)
        self.assertLessEqual(len(extract.split()), 28)

    def test_educational_qualification_keeps_original_qualification_wording(self) -> None:
        extract = extract_relevant_passage(
            CV_PASSAGE,
            "What is the candidate's educational qualification?",
        )

        self.assertIn("Bachelor of Technology (B.Tech)", extract)
        self.assertNotIn("PHONE_PLACEHOLDER", extract)

    def test_university_question_extracts_university_context(self) -> None:
        extract = extract_relevant_passage(
            CV_PASSAGE,
            "Which university is the candidate studying at?",
        )

        self.assertIn("SVYASA Deemed to be University", extract)
        self.assertNotIn("CAREER OBJECTIVE", extract)
        self.assertNotIn("WORK AVAILABILITY", extract)

    def test_missing_terms_fall_back_to_original_passage(self) -> None:
        extract = extract_relevant_passage(
            CV_PASSAGE,
            "What is the candidate's date of birth?",
        )

        self.assertEqual(extract, CV_PASSAGE)
