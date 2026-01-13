class Vehicle:
    def __init__(self, vehicle_id, brand, daily_rate):
        self.vehicle_id = vehicle_id
        self.brand = brand
        self.daily_rate = daily_rate

    def calculate_rent(self, days):
        return self.daily_rate * days


class Car(Vehicle):
    def __init__(self, vehicle_id, brand, daily_rate, seats):
        super().__init__(vehicle_id, brand, daily_rate)
        self.seats = seats

    def calculate_rent(self, days):
        return super().calculate_rent(days) + 500  # service charge


class Bike(Vehicle):
    def __init__(self, vehicle_id, brand, daily_rate, helmet=True):
        super().__init__(vehicle_id, brand, daily_rate)
        self.helmet = helmet


class RentalService:
    def __init__(self):
        self.vehicles = []

    def add_vehicle(self, vehicle):
        self.vehicles.append(vehicle)

    def show_vehicles(self):
        print("Available Vehicles:")
        for v in self.vehicles:
            print(f"{v.vehicle_id}: {v.brand} @ ₹{v.daily_rate}/day")


# Example usage
rental = RentalService()
rental.add_vehicle(Car(1, "Honda City", 1200, 5))
rental.add_vehicle(Bike(2, "Yamaha", 500))

rental.show_vehicles()
print(f"Rent for 3 days (Car): ₹{rental.vehicles[0].calculate_rent(3)}")
