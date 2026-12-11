import unittest
from types import SimpleNamespace

from environment import CarPark, LAYOUTS, CAR_TYPES
from strategies import NearestEntrance, FillFromLeft


class TestParkingStrategies(unittest.TestCase):

    def test_reversed_layout_preserves_bays(self):
        original = CarPark(LAYOUTS["baseline"])
        reversed_cp = CarPark(LAYOUTS["reversed_baseline"])

        self.assertEqual(len(reversed_cp.bays), 22)

        self.assertEqual(
            {pos: bay.kind for pos, bay in original.bays.items()},
            {pos: bay.kind for pos, bay in reversed_cp.bays.items()},
        )

        self.assertEqual(reversed_cp.entrance, original.exit)
        self.assertEqual(reversed_cp.exit, original.entrance)

    def test_strategies_differ_on_reversed_layout(self):
        cp = CarPark(LAYOUTS["reversed_baseline"])
        car = SimpleNamespace(pos=cp.entrance)

        for car_type in CAR_TYPES:
            with self.subTest(car_type=car_type):
                options = cp.free_compatible_bays(car_type)

                nearest = NearestEntrance(42).choose(
                    car, options, cp
                )
                left = FillFromLeft(42).choose(
                    car, options, cp
                )

                self.assertNotEqual(nearest.pos, left.pos)

                self.assertLess(
                    cp.distance(car.pos, nearest.pos),
                    cp.distance(car.pos, left.pos),
                )

                self.assertLess(left.pos[1], nearest.pos[1])


if __name__ == "__main__":
    unittest.main()