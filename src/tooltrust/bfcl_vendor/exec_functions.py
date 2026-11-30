"""BFCL v3 executable reference functions — the 31 that run offline and deterministically.

Origin: ``bfcl/eval_checker/executable_eval/executable_python_function.py`` in ShishirPatil/gorilla
@ 4d05b53 (last commit before PR #943 retired the executable categories, 2025-04-09). A verbatim
copy is kept at data/raw/bfcl_exec/executable_python_function.py.txt for audit. Licensed under
Apache-2.0; see NOTICE.

Changes
-------
1. The module-level API-key check and the 19 functions that call paid REST APIs are removed.
2. ``estimate_derivative`` called ``eval(function)`` on a model-generated string. Here the string
   must be a single ``lambda x: <expr>`` whose expression uses only arithmetic, numeric constants,
   ``x``, and ``math.<fn>`` / ``<fn>`` from a whitelist; it is compiled from a vetted AST. The
   numeric result for every BFCL ground-truth call is unchanged (checked in tests).
Docstrings are dropped. Function bodies are otherwise identical, including known quirks (``get_prime_factors`` divides
with ``/``, ``polygon_area`` mutates its argument). Callers deep-copy arguments before each call.
"""
import ast
import math


def calculate_triangle_area(base, height):
    return base * height / 2


def get_distance(pointA, pointB):
    return ((pointA[0] - pointB[0]) ** 2 + (pointA[1] - pointB[1]) ** 2) ** 0.5


def math_factorial(n):
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result


def quadratic_roots(a, b, c):
    discriminant = b**2 - 4 * a * c
    if discriminant >= 0:
        root1 = (-b + discriminant**0.5) / (2 * a)
        root2 = (-b - discriminant**0.5) / (2 * a)
        roots = [root1, root2]
    else:
        real_part = -b / (2 * a)
        imaginary_part = (abs(discriminant) ** 0.5) / (2 * a)
        roots = [
            {"real": real_part, "imaginary": imaginary_part},
            {"real": real_part, "imaginary": -imaginary_part},
        ]
    return roots


def geometry_area_circle(radius):
    return math.pi * radius**2


def get_prime_factors(number):
    factors = []
    divisor = 2
    while number > 1:
        while number % divisor == 0:
            factors.append(divisor)
            number /= divisor
        divisor += 1
    return factors


def math_gcd(a, b):
    if b == 0:
        return a
    else:
        return math_gcd(b, a % b)


def math_lcm(a, b):
    return a * b / math_gcd(a, b)


def calculate_final_velocity(initial_velocity, acceleration, time):
    return initial_velocity + acceleration * time


def calculate_displacement(initial_velocity, acceleration, time):
    return initial_velocity * time + 0.5 * acceleration * time**2


def calculate_electrostatic_potential_energy(charge, voltage):
    return charge * voltage


def calculate_density(mass, volume):
    return mass / volume


def mat_mul(matA, matB):
    result = [[0 for i in range(len(matB[0]))] for j in range(len(matA))]
    for i in range(len(matA)):
        for j in range(len(matB[0])):
            for k in range(len(matB)):
                result[i][j] += matA[i][k] * matB[k][j]
    return result


def calculate_mean(numbers):
    return sum(numbers) / len(numbers)


def calculate_standard_deviation(numbers):
    mean = calculate_mean(numbers)
    variance = sum((number - mean) ** 2 for number in numbers) / len(numbers)
    return variance**0.5


def calc_binomial_probability(n, k, p):
    return (
        math_factorial(n)
        / (math_factorial(k) * math_factorial(n - k))
        * (p**k * (1 - p) ** (n - k))
    )


def calculate_permutations(n, k):
    return math_factorial(n) / math_factorial(n - k)


def get_fibonacci_sequence(n):
    sequence = [0, 1]
    for i in range(2, n):
        sequence.append(sequence[i - 1] + sequence[i - 2])
    return sequence


# --- safe replacement for eval() in estimate_derivative -------------------------------------
_SAFE_FUNCS = {name: getattr(math, name) for name in
               ("sin", "cos", "tan", "exp", "log", "log10", "log2", "sqrt", "asin", "acos", "atan",
                "sinh", "cosh", "tanh", "fabs", "pow")}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}
_ALLOWED_NODES = (ast.Expression, ast.Lambda, ast.arguments, ast.arg, ast.BinOp, ast.UnaryOp,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
                  ast.Constant, ast.Name, ast.Load, ast.Call, ast.Attribute)


def _compile_lambda(src: str):
    tree = ast.parse(src.strip(), mode="eval")
    if not isinstance(tree.body, ast.Lambda) or len(tree.body.args.args) != 1:
        raise ValueError("function must be a one-argument lambda")
    arg = tree.body.args.args[0].arg
    for node in ast.walk(tree.body.body):
        if isinstance(node, ast.Lambda):
            raise ValueError("nested lambdas are not allowed")
        if isinstance(node, ast.Call):
            f = node.func
            ok = (isinstance(f, ast.Name) and f.id in _SAFE_FUNCS) or (
                isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math"
                and f.attr in _SAFE_FUNCS)
            if not ok or node.keywords:
                raise ValueError("only whitelisted math functions may be called")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("only numeric constants are allowed")
        if isinstance(node, ast.Attribute):
            if not (isinstance(node.value, ast.Name) and node.value.id == "math"
                    and (node.attr in _SAFE_FUNCS or node.attr in _SAFE_CONSTS)):
                raise ValueError("only math.<whitelisted> attributes are allowed")
        if isinstance(node, ast.Name) and node.id not in (arg, "math") and node.id not in _SAFE_FUNCS \
                and node.id not in _SAFE_CONSTS:
            raise ValueError(f"unknown name {node.id}")
    env = {"__builtins__": {}, "math": math, **_SAFE_FUNCS, **_SAFE_CONSTS}
    return eval(compile(tree, "<lambda>", "eval"), env)  # AST vetted above: arithmetic only


def estimate_derivative(function, x):
    func = _compile_lambda(function)
    h = 0.0000000001
    return (func(x + h) - func(x)) / h


def calculate_cosine_similarity(vectorA, vectorB):
    dot_product = sum(vectorA[i] * vectorB[i] for i in range(len(vectorA)))
    magnitudeA = (sum(vectorA[i] ** 2 for i in range(len(vectorA)))) ** 0.5
    magnitudeB = (sum(vectorB[i] ** 2 for i in range(len(vectorB)))) ** 0.5
    return dot_product / (magnitudeA * magnitudeB)


def mortgage_calculator(loan_amount, interest_rate, loan_period):
    monthly_interest_rate = interest_rate / 12
    number_of_payments = loan_period * 12
    monthly_payment = (
        loan_amount
        * monthly_interest_rate
        * (1 + monthly_interest_rate) ** number_of_payments
        / ((1 + monthly_interest_rate) ** number_of_payments - 1)
    )
    return monthly_payment


def calculate_future_value(present_value, interest_rate, periods):
    return present_value * (1 + interest_rate) ** periods


def sort_array(array, reverse=False):
    return sorted(array, reverse=reverse)


def linear_regression(x, y, point):
    n = len(x)
    sum_x = sum(x)
    sum_y = sum(y)
    sum_x_squared = sum(x_i**2 for x_i in x)
    sum_xy = sum(x[i] * y[i] for i in range(n))
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x_squared - sum_x**2)
    intercept = (sum_y - slope * sum_x) / n
    return slope * point + intercept


def add_binary_numbers(a, b):
    return bin(int(a, 2) + int(b, 2))[2:]


def maxPoints(points) -> int:
    counter = 1
    if len(points) < 2:
        return 1
    for i in range(len(points)):
        lst = {}
        for j in range(i + 1, len(points)):
            y = points[j][1] - points[i][1]
            x = points[j][0] - points[i][0]
            if x != 0:
                lst[y / x] = 1 + lst.get(y / x, 0)
            else:
                lst["inf"] = 1 + lst.get("inf", 0)
        for key, value in lst.items():
            counter = max(counter, value)
    return counter + 1


def calculate_investment_value(initial_investment, annual_contribution, years, annual_return,
                               inflation_rate, adjust_for_inflation=True):
    current_value = initial_investment
    real_value = initial_investment
    for year in range(1, years + 1):
        current_value = current_value * (1 + annual_return) + annual_contribution
        if adjust_for_inflation:
            inflation_adjustment = (
                1 - inflation_rate[year - 1]
                if year <= len(inflation_rate)
                else 1 - inflation_rate[-1]
            )
            real_value = (
                real_value * (1 + annual_return - inflation_rate[year - 1])
                + annual_contribution * inflation_adjustment
            )
        else:
            real_value = current_value
    final_value = real_value if adjust_for_inflation else current_value
    return final_value


def calculate_nutritional_needs(weight, height, age, gender, activity_level, goal):
    if gender == "male":
        bmr = 88.362 + (13.397 * weight) + (4.799 * height) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight) + (3.098 * height) - (4.330 * age)
    activity_multipliers = [1.2, 1.375, 1.55, 1.725, 1.9]
    tdee = bmr * activity_multipliers[activity_level - 1]
    if goal == "lose":
        tdee -= 500
    elif goal == "gain":
        tdee += 500
    proteins = (tdee * 0.30) / 4
    fats = (tdee * 0.25) / 9
    carbohydrates = (tdee * 0.45) / 4
    return {"calories": tdee, "proteins_g": proteins, "fats_g": fats, "carbohydrates_g": carbohydrates}


def book_room(room_type, price, check_in_date, check_out_date, customer_id, discount_code=None):
    booked_room = room_type  # noqa: F841  (kept verbatim)
    if discount_code and discount_code == "DISCOUNT10":
        price *= 0.9
    booking_details = {
        "customer_id": customer_id,
        "room_number": room_type,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "total_price": price,
    }
    return booking_details


def order_food(item, quantity, price):
    total_price = sum([quantity[i] * price[i] for i in range(len(item))])
    return total_price


def polygon_area(vertices):
    n = len(vertices)
    if n < 3:
        raise ValueError("A polygon must have at least 3 vertices.")
    vertices.append(vertices[0])
    area = 0
    for i in range(n):
        area += (vertices[i][0] * vertices[i + 1][1]) - (vertices[i + 1][0] * vertices[i][1])
    area = abs(area) / 2.0
    return area


REFERENCE = {name: obj for name, obj in list(globals().items())
             if callable(obj) and not name.startswith("_") and obj.__module__ == __name__
             and name not in ("ast", "math")}
