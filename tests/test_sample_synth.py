import unittest

from pipelines.sample_synth import query_answer


class SynthCompositionChecks(unittest.TestCase):
    def test_only_query_and_final_answer_are_concatenated(self):
        row = dict(query="Domanda originale?", synthetic_answer="Risposta finale.\nSeconda riga.",
                   synthetic_reasoning="REASONING MUST NOT APPEAR", query_seed_text="SEED TEXT")
        self.assertEqual(query_answer(row), "Domanda originale?\n\nRisposta finale.\nSeconda riga.")

    def test_empty_answers_preserve_sample_and_both_empty_fail(self):
        self.assertEqual(query_answer(dict(query="domanda",synthetic_answer=None)),"domanda\n\n")
        self.assertEqual(query_answer(dict(query=None,synthetic_answer="risposta")),"\n\nrisposta")
        for query, answer in [(None,None),(" ",""),(42,"risposta")]:
            with self.assertRaises(ValueError):
                query_answer(dict(query=query,synthetic_answer=answer))


if __name__ == "__main__":
    unittest.main()
