class Product:
    def __init__(self, name, price):
        self.name = name
        self.price = price

    def get_price(self):
        return self.price


class DiscountProduct(Product):
    def __init__(self, name, price, discount):
        super().__init__(name, price)
        self.discount = discount

    def get_price(self):
        return self.price - (self.price * self.discount / 100)


class ShoppingCart:
    def __init__(self):
        self.__items = []  # Encapsulation

    def add_item(self, product):
        self.__items.append(product)

    def total_bill(self):
        return sum(item.get_price() for item in self.__items)

    def show_cart(self):
        print("🛍️ Cart Items:")
        for item in self.__items:
            print(f"- {item.name}: ₹{item.get_price()}")
        print(f"Total: ₹{self.total_bill()}")


# Example usage
cart = ShoppingCart()
cart.add_item(Product("Laptop", 50000))
cart.add_item(DiscountProduct("Mouse", 1000, 10))
cart.add_item(DiscountProduct("Keyboard", 2000, 5))
cart.show_cart()
