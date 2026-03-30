"""Tests for contamination detection methods."""

import pytest

from src.contamination.exact_match import ExactMatchDetector
from src.contamination.ngram_overlap import (
    NgramOverlapDetector,
    extract_kmers,
    kmer_containment,
    kmer_jaccard,
)
from src.utils.sequence_io import BioSequence


def make_seq(id: str, sequence: str) -> BioSequence:
    return BioSequence(id=id, sequence=sequence)


class TestExactMatch:
    def test_identical_sequences_detected(self):
        detector = ExactMatchDetector()
        test = [make_seq("t1", "ACDEFGHIKLMNPQ")]
        train = [make_seq("r1", "ACDEFGHIKLMNPQ")]

        report = detector.detect(test, train)
        assert report.contaminated_count == 1
        assert report.contamination_rate == 1.0

    def test_different_sequences_clean(self):
        detector = ExactMatchDetector()
        test = [make_seq("t1", "ACDEFGHIKLMNPQ")]
        train = [make_seq("r1", "RSTUVWXYZABCDE")]

        report = detector.detect(test, train)
        assert report.contaminated_count == 0

    def test_case_insensitive(self):
        detector = ExactMatchDetector()
        test = [make_seq("t1", "acdefghiklmnpq")]
        train = [make_seq("r1", "ACDEFGHIKLMNPQ")]

        report = detector.detect(test, train)
        assert report.contaminated_count == 1

    def test_partial_contamination(self):
        detector = ExactMatchDetector()
        test = [
            make_seq("t1", "ACDEFGHIKLMNPQ"),
            make_seq("t2", "ZZZZZZZZZZZZZ"),
        ]
        train = [make_seq("r1", "ACDEFGHIKLMNPQ")]

        report = detector.detect(test, train)
        assert report.contaminated_count == 1
        assert report.contamination_rate == 0.5


class TestKmerFunctions:
    def test_extract_kmers(self):
        kmers = extract_kmers("ACDEF", 3)
        assert kmers == {"ACD", "CDE", "DEF"}

    def test_extract_kmers_short_seq(self):
        assert extract_kmers("AC", 3) == set()

    def test_containment_identical(self):
        a = {"ABC", "BCD", "CDE"}
        assert kmer_containment(a, a) == 1.0

    def test_containment_subset(self):
        query = {"ABC", "BCD"}
        ref = {"ABC", "BCD", "CDE", "DEF"}
        assert kmer_containment(query, ref) == 1.0

    def test_containment_no_overlap(self):
        assert kmer_containment({"ABC"}, {"XYZ"}) == 0.0

    def test_jaccard_identical(self):
        a = {"ABC", "BCD"}
        assert kmer_jaccard(a, a) == 1.0

    def test_jaccard_no_overlap(self):
        assert kmer_jaccard({"ABC"}, {"XYZ"}) == 0.0


class TestNgramOverlap:
    def test_identical_sequences(self):
        detector = NgramOverlapDetector()
        test = [make_seq("t1", "ACDEFGHIKLMNPQRSTVWY")]
        train = [make_seq("r1", "ACDEFGHIKLMNPQRSTVWY")]

        report = detector.detect(test, train, threshold=0.5, k=3)
        assert report.contaminated_count == 1

    def test_unrelated_sequences(self):
        detector = NgramOverlapDetector()
        test = [make_seq("t1", "AAAAAAAAAAAAAAAAAAA")]
        train = [make_seq("r1", "CCCCCCCCCCCCCCCCCC")]

        report = detector.detect(test, train, threshold=0.5, k=3)
        assert report.contaminated_count == 0

    def test_threshold_sensitivity(self):
        detector = NgramOverlapDetector()
        test = [make_seq("t1", "ACDEFGHIKLMNPQRSTVWY")]
        train = [make_seq("r1", "ACDEFGHIKLZZZZZZZZZZ")]

        report_low = detector.detect(test, train, threshold=0.2, k=3)
        report_high = detector.detect(test, train, threshold=0.9, k=3)

        assert report_low.contaminated_count >= report_high.contaminated_count
