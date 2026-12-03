import random

class Car:
    def __init__(self, car_id):
        self.id = car_id
        self.state = "arriving"
        self.bay = None
        self.time_left = random.randint(20, 100)

    def step(self, car_park):
        if self.state == "arriving":
            bay = car_park.find_free_bay()
            if bay is not None:
                car_park.occupy(bay, self)
                self.bay = bay
                self.state = "parked"
        elif self.state == "parked":
            self.time_left -= 1
            if self.time_left <= 0:
                car_park.free(self.bay)
                self.state = "gone"

class CarPark:
    def __init__(self, n_bays):
        self.bays = [None] * n_bays

    def find_free_bay(self):
        for i, b in enumerate(self.bays):
            if b is None:
                return i
        return None

    def occupy(self, i, car): self.bays[i] = car
    def free(self, i): self.bays[i] = None

    def occupancy(self):
        return sum(b is not None for b in self.bays)


def main():
    car_park = CarPark(n_bays=20)
    cars = []
    next_id = 0

    for t in range(300):
        # spawn a new car with 30% chance each step
        if random.random() < 0.3:
            cars.append(Car(next_id))
            next_id += 1

        # every car senses, decides and acts
        for car in cars:
            car.step(car_park)

        # remove cars that have left
        cars = [c for c in cars if c.state != "gone"]

        waiting = sum(c.state == "arriving" for c in cars)
        print(f"t={t:3d}  occupied={car_park.occupancy():2d}/20  waiting={waiting}")


if __name__ == "__main__":
    main()