import copy
import unittest
from benchmark.pairing import blind


class Blind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=blind.build(112,5)
        cls.known=blind.seen()

    def test_deterministic_private_groups(self):
        self.assertEqual(self.rows,blind.build(112,5))
        self.assertNotEqual(self.rows,blind.build(113,5))
        self.assertEqual(len(self.known),100)
        self.assertEqual(blind.validate(self.rows,self.known),10)

    def test_negative_controls(self):
        for mutation in ("missing","split","duplicate","near","meta"):
            rows=copy.deepcopy(self.rows)
            if mutation=="split":rows[0]["split"]="candidate_test"
            elif mutation=="missing":rows.pop()
            elif mutation=="duplicate":rows.append(rows[0])
            elif mutation=="near":
                for r in rows[2:4]:
                    r["relative_x_y_yaw_m_rad"]=rows[0]["relative_x_y_yaw_m_rad"][:]
                    r["relative_x_y_yaw_m_rad"][1]+=.0009
            else:rows[0]["mass_kg"][0]=.08
            with self.assertRaises(ValueError):
                blind.validate(rows,self.known)

    def test_yaw_wrap(self):
        self.assertTrue(blind.near(("C04",(0,0,3.14)),("C04",(.002,.001,-3.14))))


if __name__=="__main__":
    unittest.main()