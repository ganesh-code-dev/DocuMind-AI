"""Tests for the document-processing and VSM-coordination agent."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from documind_ai.ai_agent import DocuMindAgent, NO_INFORMATION_MESSAGE


class TestDocuMindAgent(TestCase):
    """Verify ingestion, extractive answers, thresholds, and safe failures."""

    @staticmethod
    def _write_document(directory: str, filename: str, text: str) -> Path:
        path = Path(directory) / filename
        path.write_text(text, encoding="utf-8")
        return path

    def test_processes_multiple_documents_and_answers_from_original_passages(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            retrieval_path = self._write_document(
                temporary_directory,
                "retrieval.txt",
                "DocuMind uses TF-IDF retrieval and cosine similarity for document search.",
            )
            unrelated_path = self._write_document(
                temporary_directory,
                "history.txt",
                "This document discusses historical events and timelines.",
            )
            agent = DocuMindAgent(chunk_size=20, overlap=2)

            added_sources = agent.upload_and_process_documents(
                [retrieval_path, unrelated_path]
            )
            response = agent.ask("Which method does DocuMind use for retrieval?")

            self.assertEqual(added_sources, ["retrieval.txt", "history.txt"])
            self.assertEqual(agent.document_count, 2)
            self.assertGreater(agent.chunk_count, 0)
            self.assertTrue(response.has_sufficient_information)
            self.assertIn("retrieval.txt", response.sources)
            self.assertTrue(response.relevant_passages)
            self.assertIn("DocuMind uses TF-IDF retrieval", response.answer)
            self.assertEqual(response["question"], response.question)

    def test_agent_returns_at_most_three_relevant_passages(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            paths = [
                self._write_document(
                    temporary_directory,
                    f"document_{index}.txt",
                    f"Document {index} explains retrieval with TF-IDF scoring.",
                )
                for index in range(4)
            ]
            agent = DocuMindAgent(chunk_size=20, overlap=0)
            agent.add_documents(paths)

            response = agent.ask("How does retrieval work?")

            self.assertLessEqual(len(response.relevant_passages), 3)
            self.assertLessEqual(len(response.scores), 3)

    def test_similarity_threshold_controls_sufficient_information(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = self._write_document(
                temporary_directory,
                "notes.txt",
                "Python supports retrieval systems and vector models.",
            )
            strict_agent = DocuMindAgent(
                similarity_threshold=0.99,
                chunk_size=20,
                overlap=0,
            )
            strict_agent.add_documents([path])

            response = strict_agent.ask("Python")

            self.assertFalse(response.has_sufficient_information)
            self.assertEqual(response.answer, NO_INFORMATION_MESSAGE)
            self.assertEqual(response.relevant_passages, [])

    def test_unknown_question_returns_no_information_message(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = self._write_document(
                temporary_directory,
                "notes.txt",
                "TF-IDF supports document retrieval.",
            )
            agent = DocuMindAgent()
            agent.add_documents([path])

            response = agent.ask("What is quantum entanglement?")

            self.assertFalse(response.has_sufficient_information)
            self.assertEqual(response.answer, NO_INFORMATION_MESSAGE)
            self.assertEqual(response.sources, [])
            self.assertEqual(response.scores, [])

    def test_empty_question_is_handled_safely(self) -> None:
        agent = DocuMindAgent()

        response = agent.ask("   ")

        self.assertFalse(response.has_sufficient_information)
        self.assertEqual(response.answer, "Please enter a non-empty question.")

    def test_none_question_is_handled_safely(self) -> None:
        agent = DocuMindAgent()

        response = agent.ask(None)  # type: ignore[arg-type]

        self.assertFalse(response.has_sufficient_information)
        self.assertEqual(response.answer, "Please enter a non-empty question.")

    def test_no_documents_returns_no_information_message(self) -> None:
        response = DocuMindAgent().ask("What is retrieval?")

        self.assertFalse(response.has_sufficient_information)
        self.assertEqual(response.answer, NO_INFORMATION_MESSAGE)

    def test_invalid_document_is_recorded_without_blocking_valid_documents(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            invalid_path = Path(temporary_directory) / "invalid.pdf"
            invalid_path.write_bytes(b"not a valid PDF")
            valid_path = self._write_document(
                temporary_directory,
                "valid.txt",
                "The valid document contains cosine similarity information.",
            )
            agent = DocuMindAgent()

            added_sources = agent.upload_and_process_documents(
                [invalid_path, valid_path]
            )

            self.assertEqual(added_sources, ["valid.txt"])
            self.assertEqual(agent.document_count, 1)
            self.assertTrue(agent.processing_errors)
            self.assertIn("Invalid PDF", agent.processing_errors[0])
            self.assertTrue(agent.ask("cosine similarity").has_sufficient_information)

    def test_documents_can_be_added_incrementally(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            first_path = self._write_document(
                temporary_directory,
                "first.txt",
                "The first document covers indexing.",
            )
            second_path = self._write_document(
                temporary_directory,
                "second.txt",
                "The second document covers cosine similarity.",
            )
            agent = DocuMindAgent(chunk_size=20, overlap=0)

            agent.add_documents(first_path)
            agent.add_documents([second_path])

            self.assertEqual(agent.document_count, 2)
            response = agent.ask("Which document covers cosine similarity?")
            self.assertTrue(response.has_sufficient_information)
            self.assertIn("second.txt", response.sources)

    def test_response_to_dict_contains_required_fields(self) -> None:
        response = DocuMindAgent().ask("question")

        response_dict = response.to_dict()

        self.assertEqual(
            set(response_dict),
            {
                "question",
                "answer",
                "sources",
                "scores",
                "relevant_passages",
                "has_sufficient_information",
                "processing_errors",
            },
        )

    def test_educational_qualification_question_retrieves_original_cv_passage(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = self._write_document(
                temporary_directory,
                "candidate.txt",
                "Candidate Profile. Educational Qualification: B.Tech in "
                "Computer Science and Engineering. "
                + "software project experience teamwork communication leadership " * 80,
            )
            agent = DocuMindAgent()
            agent.add_documents([path])

            with self.assertLogs("documind_ai.retriever", level="INFO") as captured:
                response = agent.ask(
                    "What is the candidate's educational qualification?"
                )

            self.assertTrue(response.has_sufficient_information)
            self.assertGreater(response.scores[0], agent.similarity_threshold)
            self.assertIn("B.Tech", response.relevant_passages[0].passage)
            self.assertIn("Computer Science", response.relevant_passages[0].passage)
            self.assertIn("Engineering", response.relevant_passages[0].passage)
            self.assertGreater(agent.chunk_count, 1)
            self.assertIn("Top", "\n".join(captured.output))

    def test_absent_candidate_information_is_not_invented(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = self._write_document(
                temporary_directory,
                "candidate.txt",
                "Educational Qualification: B.Tech in Computer Science and Engineering.",
            )
            agent = DocuMindAgent()
            agent.add_documents([path])

            response = agent.ask("What is the candidate's date of birth?")

            self.assertFalse(response.has_sufficient_information)
            self.assertEqual(response.answer, NO_INFORMATION_MESSAGE)
            self.assertEqual(response.relevant_passages, [])

    def test_agent_hides_unrelated_personal_details_in_cv_extract(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = self._write_document(
                temporary_directory,
                "candidate.txt",
                "SAMPLE PROFILE India | PHONE_PLACEHOLDER | "
                "EMAIL_PLACEHOLDER EDUCATION Bachelor of Technology "
                "(B.Tech) Expected graduation: 2028 SVYASA Deemed to be University "
                "KEY SKILLS English reading and comprehension WORK AVAILABILITY Remote",
            )
            agent = DocuMindAgent()
            agent.add_documents([path])

            response = agent.ask("What is the candidate's expected graduation year?")

            self.assertTrue(response.has_sufficient_information)
            self.assertIn("Expected graduation: 2028", response.answer)
            self.assertNotIn("PHONE_PLACEHOLDER", response.answer)
            self.assertNotIn("EMAIL_PLACEHOLDER", response.answer)
            self.assertNotIn("PHONE_PLACEHOLDER", response.relevant_passages[0].passage)
