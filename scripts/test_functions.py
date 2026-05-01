import unittest
import numpy as np
import necklaces
import spells

class Test_necklaces(unittest.TestCase):
    def test_cycle(self):
        og_list = [0,0,1,0]
        one_list = necklaces.cycle_list(og_list)
        neg_list = necklaces.cycle_list(og_list,-1)
        two_list = necklaces.cycle_list(og_list,2)
        
        self.assertEqual(one_list, [0,1,0,0])
        self.assertEqual(neg_list, [0,0,0,1])
        self.assertEqual(two_list,[1,0,0,0])
    def test_old_method(self):
        self.assertEqual(necklaces.generate_binary_strings(1),
                         ["0","1"])
        self.assertEqual(necklaces.generate_unique_combinations(1),[[0],[1]])

    def test_new_method(self):
        self.assertEqual(necklaces.tau_fn([0]),[1])
        self.assertEqual(necklaces.tau_fn([0,0]),[0,1])
        self.assertEqual(necklaces.tau_fn([1,1]),[1,0])

        test_output = [[0,1],[0,0]]
        self.assertEqual(necklaces.check_necklace(test_output,[0,1]),False)
        self.assertEqual(necklaces.check_necklace(test_output,[1,0]),False)
        self.assertEqual(necklaces.check_necklace([[0,0]],[1,0]),True)

        #running a few samples of the fast ones, if these are good I presume the high ones are too
        self.assertEqual(necklaces.generate_unique_combinations(3),
                        necklaces.generate_unique_binaries_ernesti(3))
        self.assertEqual(necklaces.generate_unique_combinations(4),
                         necklaces.generate_unique_binaries_ernesti(4))
        self.assertEqual(necklaces.generate_unique_combinations(5),
                         necklaces.generate_unique_binaries_ernesti(5))
        self.assertEqual(necklaces.generate_unique_combinations(6),
                         necklaces.generate_unique_binaries_ernesti(6))
class Test_spell_outputs(unittest.TestCase):
    def setUp(self):
        inp = spells.custom_spell_input("0", "abjuration", "none", "none", "blank", "instantaneous")
        self.s = spells.spell(inp, ignore_atts=True, n_pol=5, n_att=2)
        self.s.binary_array = np.array([[1, 0, 1, 0, 0],
                                         [0, 1, 0, 0, 1]], dtype=int)

    def test_single_connections_exact_entries(self):
        # Attribute 0 (k=1): bits at j=0,2 → edges (0,1) and (2,3)
        m = self.s.get_connections(att_index=0)
        self.assertEqual(m[0][1], 1)
        self.assertEqual(m[1][0], 1)
        self.assertEqual(m[2][3], 1)
        self.assertEqual(m[3][2], 1)
        self.assertEqual(np.sum(m), 4)

    def test_symmetry(self):
        for i in range(self.s.n_att):
            m = self.s.get_connections(att_index=i)
            np.testing.assert_array_equal(m, m.T)
        np.testing.assert_array_equal(
            self.s.get_connections(), self.s.get_connections().T)

    def test_zero_diagonal(self):
        for i in range(self.s.n_att):
            m = self.s.get_connections(att_index=i)
            np.testing.assert_array_equal(np.diag(m), np.zeros(self.s.n_pol))
        np.testing.assert_array_equal(
            np.diag(self.s.get_connections()), np.zeros(self.s.n_pol))

    def test_combined_is_union(self):
        single_0 = self.s.get_connections(att_index=0)
        single_1 = self.s.get_connections(att_index=1)
        combined = self.s.get_connections()
        np.testing.assert_array_equal(combined, single_0 | single_1)

    def test_all_zeros_connections(self):
        self.s.binary_array = np.zeros((2, 5), dtype=int)
        m = self.s.get_connections()
        np.testing.assert_array_equal(m, np.zeros((5, 5), dtype=int))

    def test_all_zeros_string(self):
        self.s.binary_array = np.zeros((2, 5), dtype=int)
        self.assertEqual(self.s.get_binary_string(att_index=0), "00000")
        self.assertEqual(self.s.get_binary_string(), "00000|00000")

    def test_binary_string_single(self):
        self.assertEqual(self.s.get_binary_string(att_index=0), "10100")
        self.assertEqual(self.s.get_binary_string(att_index=1), "01001")

    def test_binary_string_combined(self):
        self.assertEqual(self.s.get_binary_string(), "10100|01001")

    def test_binary_string_custom_delimiter(self):
        self.assertEqual(self.s.get_binary_string(delimiter=","), "10100,01001")
        self.assertEqual(self.s.get_binary_string(delimiter="\n"), "10100\n01001")

    def test_invalid_index_connections(self):
        with self.assertRaises(IndexError):
            self.s.get_connections(att_index=-1)
        with self.assertRaises(IndexError):
            self.s.get_connections(att_index=2)

    def test_invalid_index_string(self):
        with self.assertRaises(IndexError):
            self.s.get_binary_string(att_index=-1)
        with self.assertRaises(IndexError):
            self.s.get_binary_string(att_index=2)

    def test_consistency_with_draw_logic(self):
        """Verify adjacency matrix matches the edges draw() would render."""
        for att_idx in range(self.s.n_att):
            matrix = self.s.get_connections(att_idx)
            k = att_idx + 1
            expected = np.zeros((self.s.n_pol, self.s.n_pol), dtype=int)
            for j, elem in enumerate(self.s.binary_array[att_idx]):
                if elem == 1:
                    target = (j + k) % self.s.n_pol
                    expected[j][target] = 1
                    expected[target][j] = 1
            np.testing.assert_array_equal(matrix, expected)

if __name__ == "__main__":
    unittest.main()